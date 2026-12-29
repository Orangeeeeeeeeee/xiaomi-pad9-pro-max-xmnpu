# P2-AB2b 探针1（C box1 + dispatch=4）设备单窗结果（R147）

> 2026-12-29；ds 子代理；分支 `ds/p2-ab2b-dispatch4-window` @`ca87331`（R146 后 main）；仅新增本笔记，未 push、未改代码/工具/guard/plan/阈值/SDK。设备：小米平板 9 Pro Max，adb `192.168.233.158:5555`（单设备、单窗）。

## 1. 主机前置（全部通过）
- 产物专用目录 `artifacts/xmnpu/p2gemm_static/ab2b_dispatch4`（未用默认 `ab2b_p0b2`）：`--emit` + `--check` OK（recipe/artifacts/guard）。
- 复算：ELF 2696B `9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40`；input 32768B `ed13298534e49ca7734f94bb4524255bf89ac5a9f4cebc79cdd3e341119fcb4f`；plan 1053B `937eaa3bf29331e164cd645ed6e4c6073a53b3473aaf07a3aec670e990d47343`；expected 8192B `7dc64e4aced6e79402a48fc06fb3601bd7d688730565e005d4b3a9ae2903a58e`；meta `73fc94ea…`；rows0..1 `a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba`（==W4b pinned）。
- 测试 `test_xmnpu_p2_tma_probe_dispatch4.py` 12/12 OK；guard strict PASS（waived=12，2x ISA_CTRL_UNVERIFIED + 10x ISA_SYNC_UNVERIFIED）；`--no-waiver` FAIL errors=12；`git diff --check` 干净。

## 2. 设备安全门与执行
- 窗前：boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、`su -c id`=uid=0(root, ksu)、uptime 1006136.93、runner SHA `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986` 一致。
- 远端目录 `/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_dispatch4_20261229_191956/`（`mkdir` 无 `-p`），push 仅 ELF/plan/input/run 脚本（expected 不 push）。
- 命令（attempts=1，无重试，无变体）：持锁 `flock -x .devlock` → runner SHA 门 → `LD_LIBRARY_PATH=...` → `timeout 30 xmnpu_kgraph_run --plan tma_ab2b_dispatch4_d2k2n512.xkg --elf-dir . --in-file ab:tma_ab2b_dispatch4_d2k2n512.input.bin --out-file c:out_tma_probe_ab2b_dispatch4.bin`；host `timeout 50`。`LOCK_ACQUIRED=1`，`RUNNER_SHA_VERIFIED=1`，`dispatch=4,1,1`，`RUNNER_RC=0`，launch 0.950 ms。
- 窗后：boot_id 不变、uptime 1006200.99 单调、root 正常、runner SHA 不变；已 `rm -rf` 仅本轮时间戳目录（前缀校验，远端目录已消失）。

## 3. 分类与 rows 判定（`classify_output`，out.bin 16384B）
- **classification=`dispatch_rows_ok`（唯一 PASS）**；`rows01_exact=true`、`rows23_exact=true`、`rows47_all_sentinel=true`、`rows23_all_sentinel=false`、`spill_rows=[]`、`short_output=false`。
- rows0..3 = H1 外推（d=0..3，acc=1.0f，两步 f32 MUL/ADD 无 FMA，k0→k1）：row0 `c208da86…`、row1 `e2e97c9e…`、row2 `6c8801b1…`、row3 `aac4232e…` 均逐字节等于 expected；rows0..1 SHA `a3521e7e…`（==W4b），rows2..3 SHA `4470f7ce…`。
- rows4..7 全 `0x55` sentinel（未写越界）；全缓冲 NaN/Inf 计数 0；out.bin SHA `2dff356e92a0259512ea97a31a922abeb90d40ba672c4edf8cd6c53372bbad52`。
- G3 假设检验：rows2..3 已写且与 H1 外推一致 → **G3 未被否证**（非 `rows23_mismatch`）；本窗支持 dispatch=4 产生 4 行（rows0..3）且不越写 rows4..7。

## 4. 证据与限制
- 证据：`artifacts/xmnpu/qa/ab2b_dispatch4_evidence_20261229_191956/`（result.json/out.bin/expected.bin/health_before/health_after/device_run.txt/commands.txt/sha256sums.txt/run_dispatch4.sh/artifact_SHA256SUMS.txt，共 10 文件）；artifacts 目录为共享工作区（worktree 符号链接），不入库。RUNNER_RC/attempts/FROZEN 记录在 device_run.txt/commands.txt（非 result.json）；FROZEN=false（PASS 无需冻结）。
- 限制：单窗/单形状/单 ELF（复用 W4b）n=1。C 声明窗 [0x4000,0x4800) 超 0x1800 本窗未 fault，但**不能**证明 G2 硬件窗口 size 上限或外推 0x1800；不能声称 C box2、f10 语义、M8N 8 行/8 节点、生产就绪；dispatch=8/多轮未做且禁止。
