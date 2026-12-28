# P2-AB2b-B8 实现与验证记录（离线实现 + 已批准单窗真机验证）

- 任务：AB2b 探针 AB2b-B8（3-desc DemoAdd 模板，B TMA `512,8,1:512,8,1,1:512,8,1,1`，B box rows=8 / 0x4000 B，K=8 静态展开，dispatch=1）
- 基线：`36c2dc2`（worktree `.worktrees/ds_ab2b_b8`，分支 `ds/p2-ab2b-b8`）
- 阶段 1：仅主机/离线实现与验证；**不调用 adb/su，不 push，不执行真机**。
- 阶段 2（lead 批准后）：2026-12-28 执行唯一设备单窗，PASS；见 §9。未重试、未切换变体、未第二次执行。
- 设计稿：`notes/xmnpu-p2-ab2b-window-design.md`（未修改）；本文件记录实现、生成物 SHA、测试证据与设备前检查清单。

## 1. 交付文件

- 新增 `tools/xmnpu_p2_tma_probe_ab2b.py`：生成器与静态校验器（`--emit` / `--check`），复用 AB2a/DemoAdd 前缀、后缀与 ELF/plan 构建器；仅移动 B 窗口字并替换 body，未改生产 lowering/默认行为。
- 修改 `tools/xmnpu_guard.py`（最小新增 hunk）：新合同 `tma_probe_ab2b_b8_f32` / plan 合同 `tma_probe_ab2b_b8_f32_plan`、`PLAN_AB2B_B8_*` non-waivable 错误码、结构/词表/plan 校验、新 ELF 的 exact-SHA reviewed P1 waiver 条目（lead 批准的方案 B，见 §4）。
- 新增 `tools/test_xmnpu_p2_tma_probe_ab2b.py`：17 个测试（自含、不依赖预生成 artifacts），覆盖确定性/ SHA、窗口与几何、ELF 词表、oracle、guard 严格通过、负例、旧合同不变、slots 检查。
- 新增 `tools/xmnpu_p2_tma_probe_ab2b_run.py`：单窗设备 runner；本阶段只做 `--check` / `--dry-run` 验证，**未执行 `--run`**。
- 本文件 `notes/xmnpu-p2-ab2b-b8-implementation.md`。

## 2. 生成物与 SHA-256

默认输出目录：`artifacts/xmnpu/p2gemm_static/ab2b_b8`（ignored，未提交；可用 `--emit` 重新生成）。

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `probe_ProbeAb2bB8M8K8N512F32_2c789098ea.elf` | 3168 | `2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018` |
| `tma_ab2b_b8_m8k8n512.xkg`（plan） | 1143 | `97540bcba0c7f26afab24a744e83b062365fa7d88028f216866a5037f18c84fd` |
| `tma_ab2b_b8_m8k8n512.input.bin` | 32768 | `b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0` |
| `tma_ab2b_b8_m8k8n512.expected.bin` | 2048 | `0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2` |
| `meta.json` | 8431 | `8a0975057e35a4d738f8500dd993829632a62492dd2940af756bc3a66e2d1b42` |
| `SHA256SUMS` | 474 | `2048a9ce786a551263af44b769ecc0551368214ae8ad5b4a607b33a6fb948184` |

- kernel 名：`ProbeAb2bB8M8K8N512F32`；module 名：`probe_p2_ab2b_b8.mida`。
- `--emit` 两次（不同输出目录）逐文件 SHA 一致（已验证）。
- `--check`：退出码 0，guard strict `PASS (strict=True errors=0 warnings=0 infos=0 waived=18)`。
- `--no-waiver`：`FAIL (strict=True errors=18 ...)`（2× `ISA_CTRL_UNVERIFIED` + 16× `ISA_SYNC_UNVERIFIED`），预期行为，见 §4。

## 3. 设计核对

### 3.1 窗口、f00/f10 与 TMA

| 对象 | 值 |
|---|---|
| A 窗口 | `[0x0000, 0x0800)`，不变；word 34 `A f00 = 0xf00000000001b010` |
| B 窗口 | 由 `0x2000` 移到 `0x8000`；word 48 = `0xd2000f0100008000` |
| B 窗口区间 | `[0x8000, 0xC000)`，B box 512×8×4 = `0x4000` B |
| B f00 | `0xf000000000000010`（word 49，不变） |
| C 窗口 | `[0x4000, 0x4800)`，不变；word 153 = `0xd2001f0100004000` |
| C f10 | `0xf100000000001006`（word 154，不变） |
| shared | `0x20000`；B end `0xC000 < 0x20000`；A/C/B 窗口两两不重叠 |

- 仅改动：ELF word 48（B 窗口立即数）与 body 中每轮的 B 基址立即数（`0x8000 + 0x800*k`）；A/C 窗口、A/C 几何与 f00/f10 均保持 AB2a/stock 值。
- TMA 几何：A/C `512,1,1:512,8,1,1:512,1,1,1`；B `512,8,1:512,8,1,1:512,8,1,1`。
- plan：6 args = 3 TMA + 3 `u32:0`；`dispatch=1`，`block=512`，`traversal=0`，`shared=0x20000`；buffer 布局为 `buf ab 32768 zero` / `subbuf a ab 0 16384` / `subbuf b ab 16384 16384` / `buf c 16384 zero`。
- 词表核对：prefix 55 words（`0..54`），body 72 words（`55..126`），suffix 44 words（`127..170`），NOP padding 21 words（`171..191`），共 **192 words / 1536 B**。
- body 结构：
  - 起始 3 words：stock ramp/dtype（55、56）、累加器清零（57）；
  - 8 轮，每轮 8 words（`base=58+8k`）：`movi_v(9,4k)`、`a00 T=9 reg3`、`movi_v(2,0x8000+0x800k)`、B load cfg、`a00 T=2 reg2`、`sync4 low=0`、`MUL`、`ADD`（无 FMA）；
  - 收尾 5 words（122..126）：`movi_v(2,0x4000)`、store cfg、`a20 T=0 reg1`、`sync7`、`sync3`。
- ELF 关键位置：d44 在 12/131；D4C/06 marker 在 54/127；a00 16 个（T=9 在 `59+8k`，T=2 在 `62+8k`）；a20 在 124；exit 在 156；d60 共 16 个（8× sync4、sync7、sync3、6 个 stock suffix sync）。
- 安全结构：无 `d02/13`（无计数读/更新）、无 `d54`、无 `d4c/02` 回边；无循环/回边，单 block 单 launch。
- ABI（与 AB2a 相同）：ABI bytes `201000013026000018000000`；info `000000000000000007000000`；arg `000302030403060207020802`。6 个 halfword = `0x0300, 0x0302, 0x0304, 0x0206, 0x0207, 0x0208`：TMA 描述符 mem-mode 3、slots **0/2/4**；u32 标量 mem-mode 2、slots **6/7/8**。sreg=32、vreg=16、dsmem=128（131072 B）。

### 3.2 输入与 oracle

- seed `20261230`；输入 32768 B = `A[8,512]` (0..16383) + `B[8,512]` (16384..32767)，均为 little-endian f32。
- `A[0,k]=2^k`（k=0..7），A 其余元素 `+0.0f`；`B[k,i]=f32((k+1)*B0[i])`，`B0` 使用 AB2a 的边界 lane 集（含 `-0.0`、`2.0`、`1e-10`、`-1e-10`、`1e-20`，lane 511 = `1e20`）。
- 预期 `C[0,i]` = 按 k=0..7 顺序的两次舍入累加：`acc=+0.0f; prod=rn_f32(2^k * B[k,i]); acc=rn_f32(acc+prod)`（MUL 一次舍入，ADD 再一次；无 FMA）；仅比较 C row0 前 2048 B（512 f32）。
- 独立 CPU 标量参考逐字节匹配 expected；`B0=2.0` 的 lane1 = `3586.0`，`B0=-0.0` 的 lane0 保持 `+0.0`（非负零）；顺序舍入在 106/512 个 lane 上与“单次舍入 f64 求和”不同（测试断言至少一个 lane 不同），说明 oracle 确实约束了两次舍入语义。

### 3.3 与设计稿的差异

- 设计稿估算 body/总词数约 182 words；实际静态展开的 body 为 72 words，总 raw 171 words，固定 NOP 填充到 **192 words（1536 B）**（21 个 NOP）。这是实现选择，不改变 8 轮语义；guard/测试均按 192 words 冻结。
- 设计稿要求外层逻辑不变；实现中 plan 的注释行也参与 plan SHA 绑定，任何注释改动都会触发 `PLAN_AB2B_B8_SHA`，仅允许完全冻结的 1143 B 文件。
- 其余（窗口、TMA、f00/f10、8 轮 body、oracle、输入布局）与设计一致。

## 4. Guard 变更与 waiver 说明

- 新增合同：ELF 精确 SHA `2c789098...` → `tma_probe_ab2b_b8_f32`；plan 精确 SHA `97540bcb...` → `tma_probe_ab2b_b8_f32_plan`。
- 新增 non-waivable 错误码：`PLAN_AB2B_B8_SHA`、`PLAN_AB2B_B8_ELF_SHA`、`PLAN_AB2B_B8_ARGS`、`PLAN_AB2B_B8_TMA`、`PLAN_AB2B_B8_U32`、`PLAN_AB2B_B8_BUFFER`、`PLAN_AB2B_B8_LAUNCH`、`PLAN_AB2B_B8_LAYOUT`。
- 结构校验覆盖：3 TMA + 3 u32 参数、A/C 几何（512×1 box / 512×8 tensor）、B rows=8（P1/P2/P3 均为 `512,8`，box 0x4000 B）、窗口 A/C 不变、B `[0x8000,0xC000)` 与不重叠/`B end < shared 0x20000`、buffer 大小与布局、launch 字段、5 行 plan 语义行、ELF 192 words 全词元组、prefix/suffix/padding、f00/f10、B 窗口 d200 字、每轮 8 words 顺序（T=9、T=2、sync4、MUL、ADD）、`.k_arg` slots 0/2/4 + 6/7/8（TMA mem-mode 3 / u32 mem-mode 2）、无 d02/13、无 d4c/02、无 d54、无回边/计数。
- **lead 批准方案 B**：为新 ELF 精确 SHA 在 `REVIEWED_P1_ELF_SHA256` 增加一条 reviewed P1 条目，使其 policy-only findings（2× `ISA_CTRL_UNVERIFIED` d4c/06 + 16× `ISA_SYNC_UNVERIFIED` = 18）在 strict+waiver 下降级为 waived；`--no-waiver` 仍 FAIL 18。该条目只绑定新 ELF 精确 SHA，不改旧条目/旧阈值/SHA 集合，也不放行旧错误。
- 旧合同不变：AB2a 与 Probe-A 仍 `waived_count=11`（由 `test_old_contracts_unchanged` 验证）；214 项旧 guard 测试全部通过。
- 说明：初始任务文本写“waived 仅既有 11”，实际按 lead 后续批准的方案 B 为 **waived=18**；旧的 AB2a/Probe-A 合同仍为 11，B8 多出的 7 个是 8 轮 body 中新增的 7 个 `sync4`（同一种已知未解码/未验证 d60 形式，无新模式）。

## 5. 测试证据（主机、离线）

运行环境：`tools/mlvenv/bin/python`；worktree 缺少 ignored 夹具时临时从主仓只读 per-file symlink（测试后已清理），未修改主仓夹具。

| 测试 | 结果 |
|---|---|
| `tools/xmnpu_p2_tma_probe_ab2b.py --emit` 两次 + `--check` | 两次 SHA 完全一致；check rc=0；guard strict PASS waived=18 |
| `tools/test_xmnpu_p2_tma_probe_ab2b.py` | **17/17 OK**（几何/plan 负例、输入/oracle、ELF 词表/窗口、确定性、meta/清单、guard 负例、slots、旧合同） |
| `tools/test_xmnpu_guard.py` | **214/214 PASS**（failures=0 errors=0） |
| `tools/test_xmnpu_guard_gemm_v5_registry.py` | **7/7 OK** |
| `tools/test_xmnpu_guard_v5safe_registry.py` | **6/6 OK** |
| `tools/test_xmnpu_p2_gemm_ab2.py` | **269/269 passed**（AB2a 合同不回归） |
| `tools/test_xmnpu_p2_gemm_ab2_run.py` | **9/9 OK** |
| `tools/test_xmnpu_p2_tma_probe_a.py` | **17/17 OK** |
| `tools/test_xmnpu_p2_tma_probe_a_run.py` | **12/12 OK** |
| `artifacts/xmnpu/qa/run_local_tests.py` | **26/26 PASS**（QA 全量） |
| runner `--check` / `--dry-run` | PASS；dry-run 打印命令与证据布局，未调用 adb/su |
| runner `--run --confirm-window` | **PASS**（唯一单窗；详见 §9） |

## 6. 设备单窗 runner（本阶段未执行）

### 6.1 模式

- `--check`：仅主机预检（pin 文件/SHA、生成器 `--check`、guard strict），不触 adb。
- `--dry-run`：同样先做主机预检，再打印远端目录、run 脚本、比较字节与证据文件；不调用 adb/su。
- `--run --confirm-window`：未来经 lead 批准后执行；`--run` 不带 `--confirm-window` 会拒绝。
- 可选 `--art-dir`、`--evidence-parent`、`--timestamp`。

### 6.2 精确命令（待 lead 批准）

```bash
# 主机预检（现在可跑）
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_ab2b_run.py --check

# 主机 dry-run（现在可跑）
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_ab2b_run.py --dry-run --timestamp 20261230_120000

# 唯一设备单窗（仅在 lead 明确批准后执行；本阶段未执行）
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_ab2b_run.py --run --confirm-window
```

### 6.3 行为与安全约束

- 设备：`192.168.233.158:5555`；runner 内 pin 的 `approved_boot_id = 26dedf3e-08ea-45fa-84f7-a615a0c1101a`；若设备重启导致 boot_id 变化，runner 预检/运行会拒绝，**不要自行恢复 root 或重试**，应停止并上报。
- 持锁：远端脚本 `exec 0< /data/local/tmp/fsr4_npu/.devlock || exit 91; flock -x 0 || exit 92`；`timeout 30`；单次执行，无重试/无变体切换。
- 远端根：`/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_b8_<timestamp>`；仅 push ELF、plan、input、run 脚本；成功后 `rm -rf` 清理远端目录（异常/失败时按 FROZEN 记录并清理，需在实际 `--run` 时核实清理路径）。
- 运行：`xmnpu_kgraph_run --plan ... --elf-dir . --in-file ab:...input.bin --out-file c:out_tma_probe_ab2b_b8.bin`；输出拉回后要求 16384 B 且 `out[0:2048] == expected`（C row0），否则 FROZEN。
- 证据目录：`artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_b8_<timestamp>/`，包含 `result.json`、`runner.txt`、`guard_summary.txt`、`health_before.json`、`health_after.json`、`out.bin`、`sha256sums.txt`、`run_tma_probe_ab2b_b8.sh`；失败额外写 `FROZEN.json`。
- 健康检查：adb device/boot_id/root 前后检查；任何异常立即停。所有 adb/su 调用仅发生在 `--run` 分支；本阶段 `--check`/`--dry-run` 不调用。

## 7. 设备前检查清单（lead 批准前）

1. 确认仅授权 **一个窗口**、一个 timestamp；确认设备空闲且无其他 NPU 任务并发。
2. 确认 `--check` PASS，guard strict `waived=18`；确认 `--no-waiver` 仍 FAIL 18（预期）。
3. 确认待跑 ELF/plan/input/expected/meta/SHA256SUMS 的 SHA 与 §2 完全一致（runner 自身也会 pin）。
4. 确认设备 boot_id 仍为 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`，root 可用；若 boot_id 变化或 root 异常，停止，不执行窗口。
5. 先跑 `--dry-run --timestamp <ts>`，核对远端目录、run 脚本、evidence 目录未冲突。
6. 执行 `--run --confirm-window`；任意非零/超时/长度不符/字节不符/健康异常 → 看 `result.json`/`FROZEN.json` 并停止，不重试。
7. 窗口后确认远端清理完成、boot_id/root/健康无变化，拉回证据并报告；不做任何系统分区修改。

## 8. 已知偏差与风险

- **waiver 计数**：由“既有 11”调整为 lead 批准的 18（新 ELF 的 exact-SHA reviewed P1 条目）；旧合同仍 11，`--no-waiver` 仍拒 18。这是本任务唯一需要 lead 知悉的合同口径变化（已在 §4 说明）。
- **词数偏差**：设计稿约 182 words，实际 192 words（21 NOP pad）；已冻结并被 guard/测试固定。
- **已验证范围**：静态检查 + 唯一单窗真机 PASS（§9）；未做重复执行/变体矩阵/性能标定，后续如需调整或扩展仍须重新审批与冻结 SHA。
- **plan SHA 包含注释**：任何注释/空白改动都会使 SHA 不匹配（fail-closed）；不要手工编辑 plan。
- **runner 的 boot_id 固定**：设备重启后 runner 会拒绝；需按设备恢复流程重新获取授权/更新 runner，而不是绕过。
- **artifacts 未提交**：默认目录是 ignored；复现须先 `--emit`，或运行 runner 时显式 `--art-dir` 指向已生成的同 SHA 目录。

## 9. 设备单窗结果（lead 批准，唯一一次）

- 授权：lead 2026-12-28 批准 AB2b-B8 唯一单窗（用户 m01333 继续推进 + ds 设备探针口径）。
- 执行前核对：adb device、`M367FC`、`CP2A.260605.016`、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、`su -c id` uid=0、无其他 runner 进程、`.devlock` 可获取；主机 `--check` PASS（guard strict PASS waived=18）。
- 命令：`CASE_DIR=.worktrees/ds_ab2b_b8` 下执行 `./tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_ab2b_run.py --run --confirm-window`
- 退出码：**0**；`result.ok=true`，`attempts=1`，`retry=false`，`variant_switch=false`。
- timestamp / 远端根：`20261228_225426` / `/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_b8_20261228_225426`（已清理，复查不存在）。
- 证据目录：`artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_b8_20261228_225426/`（ignored，保留供复核）：`result.json`、`runner.txt`、`guard_summary.txt`、`health_before.json`、`health_after.json`、`out.bin`、`sha256sums.txt`、`run_tma_probe_ab2b_b8.sh`。
- 输出：`out.bin` 16384 B；全文件 SHA-256 `0fac0d4ac5141c73bc05f9e667ee6ce088582996217a3208796dd7c07f3613af`；`out[0:2048]` SHA-256 = expected SHA-256 `0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2`；**`match=true`**，输出长度检查通过。
- 执行耗时：`runner.elapsed_s=0.13`（adb shell 单次执行，含 `timeout 30` 内）；`result.started=2026-12-28 22:54:26`，`finished=2026-12-28 22:54:27`；kernel 日志 `LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`，`graph-launch ... avg=1.058 ms`，`RUNNER_RC=0`。
- 健康前后：boot_id 均为 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；uid=0；`health_before.ok=true`、`health_after.ok=true`；`transition_problems=[]`；uptime `932643.35` → `932643.78`（无重启）。
- 清理：`cleanup={skipped:false, ok:true, rc:0}`；外部复查远端窗口目录不存在。无 FROZEN 文件，无异常。设备保持可用，未重启/未改系统分区/未自行恢复。
- 证据落盘：`artifacts/xmnpu/qa/ab2b_b8_evidence_20261228_225426/`（manifest/result/expected/raw compare bytes；artifact 内含 `notes/xmnpu-p2-ab2b-b8-implementation.md`）。
- 证据落盘：`artifacts/xmnpu/qa/ab2b_b8_evidence_20261228_225426/`（manifest/result/expected/raw compare bytes；artifact 内含 `notes/xmnpu-p2-ab2b-b8-implementation.md`）。
- 结论（受控单窗探针）：AB2b-B8（B 窗口 `[0x8000,0xC000)`、B TMA `512,8,1` box 0x4000 B、K=8 静态展开无 FMA、192 words/1536 B）单窗真机行为与预期 oracle 的 `C[0,:]` 前 2048 B 完全一致；其余 C 行 `C[1..7,:]` 仍为 undefined 不作结论；`f00/f10` 语义仍未解码；**M2 仍未达成**（不扩大为通用 GEMM/生成覆盖/M2 闭环结论）。
