# P2-AB2b P0-A V1 设备单窗结果（FAIL / FROZEN）

> 日期：2026-12-29（Asia/Shanghai）· 分支：`ds/p2-ab2b-p0a-p0d`（含 `bf3818d`）
> 范围：仅 V1 唯一设备单窗；结果 FAIL，已 fail-closed 停止，未重试、无其他变体/设备操作。

## 1. 单窗执行

- 命令：`tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_p0a_run.py --variant V1 --run --confirm-window --timestamp 20261229_120500`
- 时间戳 `20261229_120500`；执行前 evidence 目录不存在；host precheck PASS；guard strict PASS（waived=18）。
- V1 单变量：B f00 `word[49]` `0xF000000000000010` → `0xF00000000001B010`（`0x10` → `0x1B010`）；plan/几何/窗/输入不变。
- 新 ELF SHA256：`71789d7c80abd8c792375f9365d161472fd8b300e9703fd032def86fd7108f4e`；
  新 plan `tma_ab2b_p0a_v1_m8k8n512.xkg` SHA256：`20c0c45d74cf8f8f8ffe6fb31579076db6ef3f5f109f5d7e17c5de7ab4024bdd`。
- 结果：**exit=1**，`SINGLE-WINDOW TMA PROBE-AB2b-P0A-V1: FAIL`；`ok=false`、`failed_at=compare`、`classification=garbage_or_nan`、`attempts=1`、`retry=false`、`variant_switch=false`；写入 `FROZEN.json`（SHA `c5eb038d4f4c5965438bafe26bbfb9cf0c460bfb33608d26723281572aaa101c`）。

## 2. 输出、比较与诊断

- `out.bin` 16384 B，full SHA256：`76709ec896da99488aef88e784ecbbc63e2927caa23f5583ad4054a7864a873c`。
- `out[0:2048]`（row0）SHA256：`87cf8dd71148169ae3b233e766614b035f6007d8a3ca2cdbe4e6e4bfe1d9391e`；
  expected row0 SHA256：`0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2` → **不一致**。
- row0：`nan=20`（索引 20,37,75,81,95,97,144,153,159,264,290,311,315,325,360,363,436,460,465,493）；`inf=5`（+Inf 254,372；-Inf 317,491,504）；`nonzero=512`。
- rows 1..7：全部为全零（每行 SHA `e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad`）；`undefined_rows=[1..7]`。
- Path C/ULP 仅诊断：`finite=false`；Path C 逐元素 512/512 失败；有限对 487 个，`max_abs=2.2719870488421074e+38`，ULP `max=3376642015`、`>1=487`、`>2=487`（20 NaN/5 Inf 不参与 ULP 比较）。
- 证据目录（工作树）：`artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0a_v1_20261229_120500`；
  主仓归档：`artifacts/xmnpu/qa/ab2b_p0a_v1_evidence_20261229_120500/`。

## 3. runner / 健康 / 清理

- runner：`LOCK_ACQUIRED=1`、`RUNNER_SHA_VERIFIED=1`、`adb_rc=0`、`rc=0`；锁内 runner SHA256 `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`；`elapsed_s=0.147`，instantiate 0.393 ms，launch avg 1.061 ms；`RUNNER_RC=0`。
- 健康：before/after 均 `ok=true`；boot_id 均 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；root `uid=0(root)`/ksu；`transition_problems=[]`；无重启、无 root 丢失。
- 清理：`ok=true`、`rc=0`、`verify_rc=0`、`remote_gone=true`、`verify_status=REMOTE_GONE`；远端唯一目录 `/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_p0a_v1_20261229_120500` 已删除并只读复核。
- `bf3818d` 仅增强清理阶段：`rm -rf` 后追加只读 `test ! -e` 复核（失败即 cleanup FROZEN），P0A 测试 34/34 PASS；本次窗使用该 runner。

## 4. 边界

- 仅 V1 单窗 FAIL；V3 未执行；V2 保持 deferred；P0-B / 原 W4b-lite 仍暂缓。
- 不推断 V1 FAIL 根因（留 lead/beam 审阅）；不宣称 M2 达成或验收口径/判定变化；未改工具/合同/阈值/代码，不执行其他设备操作，不 push。
