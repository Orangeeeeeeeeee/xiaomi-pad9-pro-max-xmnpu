# P2-AB2b P0-D-safe（B box8 + dispatch=2/K=2）设备单窗结果

> 日期：2026-12-29（Asia/Shanghai）· 分支：`ds/p2-ab2b-p0a-p0d`（基线含 `891500d`）
> 范围：仅 P0-D-safe 唯一设备单窗；P0-A V1/V3 未跑，V2 deferred。**单窗 PASS，仅此一次**。

## 1. 单窗执行

- 命令：`tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_p0d_b8_run.py --run --confirm-window --timestamp 20261229_120000`
- 时间戳：`20261229_120000`（本地执行 2026-12-29 11:59:33–11:59:35）。
- 执行前证据目录不存在；host precheck PASS；guard strict PASS（waived=12）；plan/ELF SHA 匹配。
- 结果：`exit=0`，`SINGLE-WINDOW TMA PROBE-AB2b-P0D-B8: PASS`；`ok=true`、`failed_at=null`、`attempts=1`、`retry=false`、`variant_switch=false`、无 `FROZEN.json`。
- evidence：`.worktrees/ds_ab2b_p0a_p0d/artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0d_b8_20261229_120000`；lead 已归档到主仓 `artifacts/xmnpu/qa/ab2b_p0d_evidence_20261229_120000/`。

## 2. 数值与比较

- `out.bin` 16384 B，full SHA256：`99208cc8f0248687b2f84fa9c3daeb5aa933aa90b3e3a99e737ee0def7f9e436`。
- `out[0:4096]` SHA256：`a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba`，与 P0-D H1 expected **逐字节一致**（`match=true`、`output_size_ok=true`、`classification=h1_exact`）。
- `out[0:2048]`（row0）SHA256：`c208da86bd1f24e399e744b64d45ee9e59e309026781698c018a1ed598265e0d`，与 expected row0 一致。
- row0：lane0 `3.358025074005127`，lane1 `1.449074149131775`；nan=0、inf=0、nonzero=512。
- row1：SHA256 `e2e97c9eb316e38bd0cbda423456cfcaaf73274b279a40f04dbcf00c230843be`；lane0 `3.7160496711730957`，lane1 `2.0462963581085205`；nan=0、inf=0、nonzero=512。
- rows 2..7（`undefined_rows`，未定义、不参与比较）：均为全 `+0.0f`，每行 SHA256 `e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad`；nan=0、inf=0、nonzero=0。
- Path C/ULP 诊断（仅诊断，不替代 bit-exact 判据）：`finite=true`；`max_abs=0.0`；`max|ref|=33.94928741455078`，limit=`0.6989857482910157`，逐元素 fail=0；严格 ULP `max=0`、`>1=0`、`>2=0`。

## 3. runner / 健康 / 清理

- runner：`adb_rc=0`、`rc=0`、`LOCK_ACQUIRED=1`、`RUNNER_SHA_VERIFIED=1`；锁内 runner SHA256 `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`（179896 B）；`elapsed_s=0.138`，instantiate 0.317 ms，launch avg 1.053 ms。
- 健康：before/after 均 `ok=true`，boot_id 均 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`，root `uid=0(root)`/ksu，`transition_problems=[]`；无重启、无 root 丢失。
- cleanup：`ok=true`、`rc=0`，runner 仅清理远端唯一目录 `/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_p0d_b8_20261229_120000`；未执行其他设备操作/重试/变体切换。

## 4. 结论与边界

- H1 确认：B box8 + dispatch=2 + K=2 单节点输出与 W4b-lite H1 expected 逐字节一致，h1_exact。
- 边界：仅一次单窗、单形状/单 kernel；P0-A V1/V3 未跑、V2 deferred；P0-B/原 W4b-lite 设备窗暂缓；TMA 窗口语义仍待 Q95/权威证据；M2 未达成、验收口径/判定不变；不宣称生产化。
- 本笔记仅记录结果，不改工具/合同/代码/阈值，不 push；证据与归档由 lead 复核。
