# P4 Route A stock GEMM flatten / batch 真机单窗结果（Q66 配套，R125 基线）

- 分支 `ds/p2-gemm-flatten-batch-verify`（基线 `a3abcc0`/R125）；工具与离线笔记见 `notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify.md`（commit `e7e0cb9`，本笔记不改该提交内容）。
- 范围：Q61 宽填充修复的 flatten / batch 两个 call site 的真机数值验证，仅两主形各一窗；**C64 未执行**。
- 设备：M367FC / `192.168.233.158:5555`，boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`，runner `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`/179896B；两窗均经 lead 独立批准、各执行一次。

## 两窗结果（均 exit 0，`SINGLE-WINDOW DEV VERIFY: PASS`）

| 项 | batch 窗 `20261229_063500` | flatten C32 窗 `20261229_063600` |
|---|---|---|
| 形状 | B=2,M=4,K=64,N=128 | C=32,H=4,W=4,K=512,N=128 |
| 远端目录 | `/data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_batch_20261229_063500` | `…/dev_verify_gemm_flatten_20261229_063600` |
| result.json | ok=true, blocked=false, frozen=false, errors=[] | 同左 |
| lock/sha/runner | lock_acquired=true, sha_verified=true, runner_rc=0, adb_rc=0 | 同左 |
| runner elapsed | 0.148s；`graph-launch nodes=10 iters=1 avg=1.393 ms` | 0.151s；`graph-launch nodes=3 iters=1 avg=1.070 ms`（n0 copy2d→n1 convSplitHW→n2 copy2d） |
| Path C max_abs / limit | **0.0013804435729980469** / 0.08001679420471192 | **0.000881195068359375** / 0.082644624710083 |
| f16 操作数参考 | max_abs 0.0009799003601074219 / limit 0.08002325534820556 | max_abs 0.0007059574127197266 / limit 0.08264482975006104 |
| 输出 raw / payload | 4096B / 2048B（[2,4,128]） | 4096B / 256B（[1,128]） |
| y.bin sha256 | `bf2fe9682bcd18aeb56ac64e505a9a4b56e9e332e5dbcae80ef56895fa6aaa2c` | `fad93e8723aecfd28a3f1601779c1c10901d7e1dab0ef669a8ea88d0f32b1008` |
| payload sha256 | `2643998130dce401b24261ade18e29383b1b029bb7adc8ac7c23182a9a29803b` | `1a3ac572936d0ee75457a3c7adc3bf194873b43c430337d7df3e51bf00ec9171` |
| 期望 golden f16 sha | `3c4774d0937876d5b1f9741947dc972b94dddf7732c88ad538783802b3f9b809` | `dd0dfa9ddb70d2cff5496878ef43a7fc3477414c283d748982301cb3b23fb481` |
| ULP（仅诊断） | max 2424；gt1=160, gt2=98, gt4=50, within_2=926/1024 | max 20；gt1=17, gt2=8, gt4=5, within_2=120/128 |
| health before/after | boot_id 均 `26dedf3e…`；uptime 960059.83→960060.33；uid=0(root)/ksu | boot_id 均 `26dedf3e…`；uptime 960147.27→960147.75；uid=0(root)/ksu |
| cleanup | rc=0；远端目录已删，只读复核 REMOTE_GONE | rc=0；远端目录已删，只读复核 REMOTE_GONE |

- 两窗 `steps`（mkdir+push）全 rc=0；evidence `sha256sums.txt` 全 OK（batch 27 行 / flatten 26 行，含运行输出与文件）；无 FROZEN/BLOCKED，无重试、无变体切换、无单窗双执行。
- ULP 大值来自 f16 偏差 + 按指数定义 ULP；Path C（f32 显式累加、atol=rtol=2e-2）为主要判据且均远低于 limit。

## 证据路径（主仓 artifacts，gitignored，未入库；21 文件/22 条目）

- `artifacts/xmnpu/dev_verify_gemm_flatten_batch/batch/evidence_dev_verify_gemm_batch_20261229_063500/`
- `artifacts/xmnpu/dev_verify_gemm_flatten_batch/flatten_c32/evidence_dev_verify_gemm_flatten_20261229_063600/`
- 每目录含 result/compare/health_before/health_after/cleanup/runner/preflight/push/pull/host_summary/golden/manifest/guard_*/y.bin/y_payload/expected_y.f16.bin/sha256sums.txt 等。

## 主机可验证 SHA（两窗重建一致）

- 公共 ELF：`convSplitHW.elf` `1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8`(5168B)；`demo_add_f16_copy.elf` `0721c0252474cd3a9faf3086bffee64cf515c57921ca6db71f8e7cf4919f8d98`(2600B)。
- batch：plan `128d79f60503deb0ef4bd6bf12259622bc453a42e8880ce338b13d9e23f83797`(5212B)；模型 `ec7c0741…`(32944B)；输入 padded `9475b70b1e3bdd389dbd2e576c9c6ef33b03813114fb1e53a1e9d295e58f1eb2`(5120B)；const×2 `c9c90792…`(20480B)。
- flatten C32：plan `4c1bd1bf19f203cdc99b8a0c325c5bb1616f16b0d182aafe47b840aa150fa249`(1911B)；模型 `779c73a9…`(262383B)；输入 padded `ebcaf369f5f6e3489b2c14b4d0cf2a6131c87037409ec78bf3b0a4b792b27797`(5120B)；const `5356cde4…`(135168B)。

## 复现（仅主机；真机需另行批准）

- `tools/mlvenv/bin/python tools/xmnpu_dev_verify_gemm_flatten_batch.py --shape batch`（host-only）
- `tools/mlvenv/bin/python tools/xmnpu_dev_verify_gemm_flatten_batch.py --shape flatten`
- 真机窗（本次已用；**未获新批准前勿重跑**）：`--run-device --confirm-window --timestamp <YYYYMMDD_HHMMSS>`；每窗新建唯一 remote 目录与 evidence 目录，目录已存在即拒绝。

## 纪律 / 边界 / 待决

- 两窗为预审驱动的单次验证，非 C64、非多窗统计、非性能 A/B、非生产化/M2/验收口径变更；**Gate M2 未达**；Route A 默认路径仍待 P1-1/P1-2 决策。
- 主机 interpret 仅证明数值/布局；真机 w=19 非对齐输入读 + KW=4 全窗与 batch 子缓冲/plan 别名已由本次设备结果覆盖两主形。
- 所有设备操作遵守 §2 红线：`.devlock` 持锁、`timeout 30`、仅 `/data/local/tmp/fsr4_npu` 写入、无系统分区改动、无重启；boot_id/root 前后一致。
