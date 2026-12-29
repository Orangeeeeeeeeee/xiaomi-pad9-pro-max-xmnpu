# P4 Route A stock GEMM flatten/batch 真机单窗结果独立复核（Q71）

- 复核对象：`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify-result.md`（`a74e462`，51 行）与两窗真机证据。
- 方式：主机只读离线；独立脚本自实现比较数学（不导入被审工具），逐项复算；未触设备、未改工具/测试/笔记、未 push。
- 分支 `qwen/p2-gemm-flatten-batch-result-review`，基线 `a74e462`。

## 结论：PASS（无 P0/P1；2 项 P2 观察，均不阻塞）

## 独立复算（自 y.bin/expected/golden 复算，与 compare.json 逐位一致）

| 项 | batch `20261229_063500` | flatten C32 `20261229_063600` |
|---|---|---|
| sha256sums | 27/27 OK | 26/26 OK |
| result 关键字段 | ok/blocked/frozen/errors/lock/sha/runner_rc/adb_rc 全过 | 同左 |
| Path C max_abs / limit | 0.0013804435729980469 / 0.08001679420471192 | 0.000881195068359375 / 0.082644624710083 |
| f16 操作数 max_abs / limit | 0.0009799003601074219 / 0.08002325534820556 | 0.0007059574127197266 / 0.08264482975006104 |
| raw/payload | 4096B/2048B [2,4,128] | 4096B/256B [1,128] |
| y.bin / payload / golden sha | bf2fe968… / 26439981… / 3c4774d0… | fad93e87… / 1a3ac572… / dd0dfa9d… |
| ULP（诊断） | max 2424, gt2=98, within2=926/1024 | max 20, gt2=8, within2=120/128 |
| health/transition/cleanup | boot_id 26dedf3e… 前后一致, uptime 960059.83→960060.33, transition=[], cleanup rc=0 | uptime 960147.27→960147.75, 同左 |

- 复算覆盖 max_abs/mean_abs/limit、got/expected sha256、ULP 全字段、got/expected_max_abs、`y_payload==y.bin[:payload]`、golden 参考 .npy sha、input padded（前缀==payload、余零）、模型/plan/ELF/const sha 前缀——全部与笔记/证据一致，**0 不一致**。
- runner pin：`tools/npu/out/xmnpu_kgraph_run` sha256=`6cccfb7a…3986`、179896B，与笔记一致。
- 测试：`tools/test_xmnpu_dev_verify_gemm_flatten_batch.py` **36/36 PASS**（9.8s，fake adb，TMPDIR=/vol1 临时目录，跑毕清理，worktree 干净）。

## 证据/文件核对

- 两窗证据文件清单与 sha256sums 全过；steps（mkdir+push）全 rc=0；无 FROZEN/BLOCKED、无重试、无变体、无单窗双执行。
- guard_host PASS（0 违规/0 警告）；guard_plan PASS（waived=42 均为基线 ELF 匹配既有语料的策略降级，非新增 waiver），与 OC 工具已知 waiver 一致。
- commit 范围：`a74e462` 仅改结果笔记（51 行）；`e7e0cb9` 仅新增工具/测试/预检笔记；未改生产代码/guard/waiver/验收。安全审计 `c59f13a`、Q66 预审 `49472da` 边界一致。

## 问题分级

- P0：无。P1：无。
- P2-1：`attempts` 字段在 result/preflight/manifest 均缺失（Q63 已列 P2 观察）；单次执行由 fail-closed 协议与测试保证，建议后续补字段。
- P2-2：笔记"REMOTE_GONE 只读复核"为断言，证据中无独立 existence 复查文件；可验证证据为 cleanup `rm -rf` rc=0（本次未触设备，无法独立复查远端）。

## 限制与残余

- C64 未执行/无证据（flatten_c64 目录无 evidence）；两窗为单窗，非多窗统计、非性能 A/B、非生产化、非 Gate M2/验收口径变更。
- 严格 ULP 仅诊断：batch max 2424 ULP、within2 926/1024，flatten max 20、within2 120/128，均未达 ≤1–2 ULP；判据以 Path C max_abs≤limit 为主（裕度 >50×）。
- 性能未测；W=19/KW=4 真机正确性以本次单窗为准，主机 interpret 不外推。
- Route A 默认路径仍待 P1-1/P1-2 决策。