# P2-AB2b P0-B C box2（plan-only）设备单窗结果（FAIL / FROZEN）

> 日期：2026-12-29（Asia/Shanghai）· 审批：用户 m04376 批准探针、m04387“AB2 完整实现后再 v1.0”。
> 工作树 `.worktrees/ds_ab2b_p0b_device`，分支 `ds/p2-ab2b-p0b-cbox2-device`，基线 main `102a874`；仅新增本笔记并单独提交（不 push、不改 main/其它工作树）。
> 范围：P0-B C box2 plan-only 唯一一次设备单窗；**FAIL，已 fail-closed 冻结，未重试、未跑其它探针**。

## 1. 离线复核（未触设备）

- `xmnpu_p2_tma_probe_p0b.py --emit` rc=0；`--check` rc=0；6 件产物 SHA 与 PINNED 全部一致：
  ELF 3168B `2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018`；
  plan 1072B `610d21f88cbad3f79978d5d6be8f1f9188e136488bdcc361e92e47069826993e`；
  input 32768B `b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0`；
  expected 2048B `0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2`；
  meta 15584B `f91d5410d7d3987f8711172663131e0107e42d0a5b29a26fe210c3100a27ce8b`；
  SHA256SUMS 495B `140d2855c5a8c98f1dfdf2c846317fe84ea8b5bdd0ae9c43b18d7df8e6f35b57`。
- guard strict `PASS errors=0 waived=18`（ISA_CTRL_UNVERIFIED×2 + ISA_SYNC_UNVERIFIED×16）；
  `--no-waiver` 仍 `FAIL errors=18`；runner `--check` rc=0 PASS；`--dry-run` rc=0，未调用 adb/su。
- 产物目录 `artifacts/xmnpu/p2gemm_static/ab2b_p0b_cbox2/`（gitignored）；离线阶段用临时 symlink 挂主仓 `artifacts`，结束已移除。

## 2. 设备预检（只读）

- `192.168.233.158:5555`，adb `device`，`ro.product.device=yingtian`；主机无其它 adb/push 探针进程。
- `boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a`（符合批准值）；`su -c id` 为 `uid=0(root)`、context `u:r:ksu:s0`。
- 远端 runner `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` SHA256 `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`（符合钉死值）；uptime `986755.60`，`.devlock` 存在。

## 3. 单窗执行

- 命令（仅执行一次，外层 `timeout 120`）：`tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_p0b_run.py --run --confirm-window`（实际解释器为主仓 `tools/mlvenv/bin/python`）。
- 时间：start `2026-12-29T13:56:24+08:00`，end `2026-12-29T13:56:26+08:00`；外层 rc=1；脚本 `SINGLE-WINDOW TMA PROBE-AB2b-P0B: FAIL`。
- 证据目录（主仓）：`/vol1/1000/DeepSeek 工作区/小米Pad项目/artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0b_20261229_135624/`（worktree 经 symlink 访问，本地保留）。
- 证据文件 SHA256（均与 `sha256sums.txt` 复算一致）：FROZEN.json `a7f5d55ae472a6c4c287ac8960e8732581dd6607d42baccbecb4e6e9a767f0f3`；
  result.json `488e0e73e9c5116eff88c5ed0e13030d5167eea4faca3dea653aff10630b9bf9`；out.bin `4be2a3dfa5e77380a7619fedcf2829bf1b833f3e3ebd37bda0f9d2ee61b01bc7`；
  runner.txt `e8aa7f4618ea5caef122284069f9824b0a345d4daaf2de08069478a75c8e6882`；health_before.json `08c1083c57ed0e8e959d72dceaa154d66cdd67b6afa375a698f577e8f512ff77`；
  health_after.json `9549e286f2cbb5cd5cdbc6601d922839565d0c2ef43930f9526e389385b123e0`；guard_summary.txt `0ba4d1d218f18df66188ce4803651f0e2005bb80503074cc43be1b2ccf3f075f`；
  `run_tma_probe_ab2b_p0b_cbox2.sh` `189b2abf247d75fc0ee575e00eb1f6deb744e3c7ca6113ca4d015c9e5466d810`；sha256sums.txt `53154072a1b9339afae91cad8d93488503c06f06328a8c7dcdb51874069c74c4`。

## 4. 结果与判定

- result.json 关键字段：`ok=false`、`attempts=1`、`retry=false`、`variant_switch=false`、`failed_at="compare"`、
  `classification="garbage_or_nan"`、`contract_row0_exact=true`、`rows1_7_zero=false`、`output_size_ok=true`、
  `remote_runner_sha_verified=true`、`transition_problems=[]`；remote_dir=`/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_p0b_20261229_135624`。
- `out.bin` 16384B，full SHA256 `4be2a3dfa5e77380a7619fedcf2829bf1b833f3e3ebd37bda0f9d2ee61b01bc7`；`output_size_ok=true`。
- row0：`out[0:2048]` SHA256 `0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2`，与 B8 expected **逐字节一致**（`contract_row0_exact=true`）；float nonzero=511、nan=0、inf=0。
- row1：SHA256 `2420ecf5a561da32d21e54e355a12219c4f6fde8842b34d4cfd42bf5706bbd02`；nonzero=512/512、**nan=2**、inf=0；`match_expected=false`、`classification=garbage_or_nan`；有限值约 `-3.39e38..2.44e38`，非预期数值。
- rows1..7：非全零（首行 row1 全非零）；rows2..7 全零，每行 SHA256 `e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad`、nan=0/inf=0。
- NaN/Inf：仅 row1 有 2 个 NaN、0 Inf，其余行无。
- B 区污染：脚本只回读 C 的 16384B，**未回读 B 区**，本窗无 B 区直接验证结果；row1 位于 C 物理缓冲偏移 `0x4800..0x5000`（C 物理 `[0x4000,0x8000)`、B 基址 `0x8000`），地址未越过 C 上界、不与 B 重叠，但不对 B 区状态作无证据推断。
- runner 日志：`LOCK_ACQUIRED=1`、`RUNNER_SHA_VERIFIED=1`、instantiate 0.316 ms、launch avg 1.099 ms、`RUNNER_RC=0`；无挂起/超时。

## 5. 健康、清理与边界

- 健康：before/after 均 `ok=true`，boot_id 前后均 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`，root 均 `uid=0(root)`/ksu，无重启/root 丢失；`transition_problems=[]`；只读 health-after 复核 boot_id、root、runner SHA 均一致。
- 清理：`cleanup.ok=true`、`rc=0`；远端本轮目录已删除（只读 `ls` 确认不存在）；本地证据目录保留，未删除。
- 解释（按安全评审矩阵）：row0 exact + rows1..7 非零（row1 全非零且含 2 个 NaN），脚本以 `garbage_or_nan` 冻结于 compare；符合“可能 box2 写入/越合同或内核异常”停线条件，**不是 box2 成功，也不能据此推断 C_SETUP/f10 语义**；row1 数值来源、是否 box2 第二行及 B 区状态均需离线分析，不重跑。
- 边界：仅此一次单窗，未重试；未改 C_SETUP/f10/C window（仍 `[0x4000,0x4800)`、f10 `0x1006`）；未改 ELF/plan/工具/guard 合同/waiver/其它文档；未跑 P0-C、V3 或其它探针；不 push。下一步由 lead/beam 离线复核 row1 NaN/值分布与窗口/box2 语义，再决定合同或解码方向；用户 m04387 的“AB2 完整实现后再 v1.0”不变。
