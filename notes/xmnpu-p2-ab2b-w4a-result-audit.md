# Q54：AB2b-W4a 设备结果与证据独立复核

- 复核：本地 Qwen 子代理（只读、主机离线、不触设备、不改代码、不 push）
- 工作树 `.worktrees/qwen_ab2b_w4a_result_audit`，分支 `qwen/p2-ab2b-w4a-result-audit`，基线 `e8d6391`
- 依据：本工作树 `notes/xmnpu-p2-ab2b-w4a.md` §10；`ds/p2-ab2b-w4a`（`5965ffb`/`e8d6391`）；Q53 审计 `8cfcbb0`；W4a 设计 `9805ad4`；Q50 `d617f5b`；Q51 `8efbfd2`
- 证据：主仓 `artifacts/xmnpu/qa/ab2b_w4a_evidence_20261229_031000/`（8 文件）；静态产物 `artifacts/xmnpu/p2gemm_static/ab2b_w4a/`

## 结论

**证据足以支持 W4a PASS + H1 全 8 行 + d=7 不 fault。** 单窗 20261229_031000，attempts=1、无重试/变体切换；`out.bin` 与 `expected.bin` 逐字节一致（`66878cb4…`），独立主机复算（MUL→ADD、两次 f32 舍入、无 FMA）逐位相符；全 8 行 h1_exact，d=7=(256,2304) 不 fault。Q53 P1①（d=7 14336B OOB 读）未兑现为 fault/hang。健康干净、清理 OK、无 FROZEN；guard/runner fail-closed、旧合同无回归。**无 P0/P1 阻断**，仅低严重度文档路径引用与 Q53 既有 P2 建议。

## 复算结果（独立）

- `out.bin` 16384B == `expected.bin` 逐字节（cmp 通过）；sha256 均 `66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2`。
- 非零 float32 共 16 个，偏移 0/4、2048/2052、…、14336/14340（行距 2048B=512 lane，lane0/lane1 非零）。
- 逐行 d=0..7：lane0=2^(d+1)、lane1=2^(d+1)*(d+2)、L=2^(d+1)、R=d+2，余 510 lane 全 +0.0f → 全 OK（2/4、4/12、8/32、16/80、32/192、64/448、128/1024、256/2304）。
- NaN=0、Inf=0、无全零行；主机独立参考复算 == `out.bin`（sha `66878cb4…`）。
- `input.bin` 32768B 解析：A[d,0]=2^(d+1)（余 0）、B[d,0]=1.0、B[d,1]=d+2（余 0）→ 与合同一致。
- 独立重跑：W4a 单测 **34/34 OK**（含全部 fail-closed 负例）、guard 单测 **214/214 OK**（旧合同无回归）；symlink 夹具清理后 git status 干净。

## 逐项证据核对

| 项 | result.json/实测 | 判定 |
|---|---|---|
| 8 证据文件 sha256 | 实测全等于 `sha256sums.txt` 与 §10 表（sha256sums.txt 自身 `ac1f0a5b…` 已记于 §10） | ✓ |
| 6 静态产物 sha256/大小 | ELF `1b34824c…`/2656B、plan `c1a98975…`/961B、input `379fd698…`/32768B、expected `66878cb4…`/16384B、meta `3d7a8973…`、SHA256SUMS `f462add7…` | ✓ |
| attempts/retry/variant_switch | 1 / false / false | ✓ |
| failed_at/error | null / null | ✓ |
| output_bytes/size_ok | 16384 / true | ✓ |
| undefined_rows | [] | ✓ |
| out_full/out/expected sha | 三者均 `66878cb4…` | ✓ |
| classification/match | h1_exact / true | ✓ |
| runner SHA 门 | `6cccfb7a…` 锁内 `sha256sum` 计算并比对（非仅记录）：`remote_runner_sha_verified=true`、`recorded_only=false`；`runner.txt` `LOCK_ACQUIRED=1`/`RUNNER_SHA_VERIFIED=1`/`RUNNER_RC=0` | ✓ |
| boot_id | before=after=`26dedf3e-08ea-45fa-84f7-a615a0c1101a`（=approved_boot_id），uid=0 ksu，`transition_problems=[]` | ✓ |
| cleanup | skipped=false、ok=true、rc=0，仅删本轮远端时间戳目录 | ✓ |
| FROZEN | 无实际 FROZEN（仅 result_matrix 条件性 next_step 文本）；无 `FROZEN.json` | ✓ |
| 计时 | elapsed_s=0.14；instantiate 0.326ms；graph-launch nodes=1 iters=1 avg=1.354ms | ✓ |
| guard | PASS strict waived=11（2×ctrl+9×sync 由 W2 P1 waiver 覆盖）；`--no-waiver` 负向 FAIL 11 | ✓ |
| rows/result_matrix | 8 行 match_expected=true、h1_exact、nonzero_count=2、nan/inf=0；矩阵首行 H1 确认 | ✓ |

## 发现与严重度

- **P0：无。P1：无。** 无代码级或证据级阻断。
- **低-1（文档路径引用）**：§10 记证据目录为 `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w4a_20261229_031000/`（runner 原始生成路径，仅存于 `ds_ab2b_w4a` 工作树），而实际复核归档在 `artifacts/xmnpu/qa/ab2b_w4a_evidence_20261229_031000/`。两处 8 文件逐字节一致（cmp 全 IDENTICAL，无篡改）。建议 §10 补注归档路径或统一引用。
- **低-2（静态产物状态）**：`meta.json` `device_verified=false` 与 plan 头 "device NOT RUN" 为跑前静态生成态（跑后未更新）；设备 PASS 另记于 result.json/§10。一致非矛盾，勿误读静态产物为"未跑"。
- **Q53 沿用（P2，非阻断）**：① 脚本 exit 91/92/93 不回显 `RUNNER_RC` → 分类标签误导；② `classify_output` `short_ok` 死参数、`VALID_OUTPUT_BYTES` 未用；③ W4a 单测仅 mock 健康路径（本轮 34/34 重跑确认缺口仍在，Q53 独立探针已补验 fail-closed）。建议排入 R120 集成批或 W4b 前修。
- **标签/SHA 一致性**：plan marker 恰 1 个 `P2-AB2b-W4a`（无 W2/W3 marker）；meta `stage=P2-AB2b-W4a`；runner SHA pin `6cccfb7a…` 在 result.json/run 脚本/runner.txt 三处一致；sentinel/nonlinear/collision_free 一致。未见标签不一致。

## 残余风险与后续建议

- **f00/f10**：A `0x1b010`/C `0x1006`/B `0x10` 与 W2/W3 未变，本轮设备确认不 fault；但钉扎本设备/驱动，生产化需复核。
- **C box>1 / C_SETUP**：W4a 仅测 C box1（2048B 单 box）；C 多 box 与 C_SETUP 未测，生产化前须覆盖。
- **W4b K=8**：本轮仅 K=1；K=8 累加/多轮为下一步（W4a 通过后才可议，Q53 §6）。
- **性能**：仅单 graph-launch avg=1.354ms，无吞吐/基准/多窗重复性统计。
- **health 型号/版本**：`device_health` 无型号/版本断言（Q53 P1②）；boot_id 已钉扎、lead 预检确认 M367FC/CP2A.260605.016；建议后续补 `ro.product.model`/build 断言。
- **runner SHA 仅此 pin**：SHA 门依赖单一 pin `6cccfb7a…`（179896B）；runner 升级须同步更新 pin，否则 fail-closed。
- **对生产化/M8N 影响**：W4a 为结构探针（单节点 dispatch=8/K=1/B box8），非生产路径；M8N 默认路径不受本探针影响（Q53 确认 M8N waived=18 无回归）。生产化仍需 W4b、C box>1/C_SETUP、性能、多窗、型号/版本断言并融入通用编译器（非手写 plan）。若 P1 风险不可接受，Q53 §5 替代：保留 M8N 默认 / dispatch=4 分步 / W4b 机制探针。**（2026-12-29 R140/Q114 口径更正）**：“M8N 默认路径/保留 M8N 默认”仅指本次探针不改变 M8N 现有受控基线；M8N 为探针专用/opt-in 候选、非生产默认，通用 GEMM 默认 Route A（Q105/Q110/Q111）。

_复核完成：2026-12-29；只读、主机离线、无设备接触、无代码改动、不 push。仅新增本笔记。_