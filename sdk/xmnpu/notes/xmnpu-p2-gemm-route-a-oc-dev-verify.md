# Route A stock GEMM OC>64（N=128）真机单窗验证准备

2026-12-29 | 分支 `ds/p2-gemm-n128-verify`（基线 `591c43c`）| 状态：**主机离线 PASS；未触设备；待 lead 批准单窗**。

## 最小验证形状
- 固定 seed `20261229`；ONNX `MatMul`：`a (4,256) normal_f32` × `w (256,128) normal/sqrt(256)_f32`（f16 运行时）；输出逻辑 `(4,128)`；`in_a` 6144B（payload 2048 零填充）、`v_y` 4096B（payload 1024）。
- 依据：`N=128 > 64 = align16(N)` 触发 Q61 `_emit_gemm_stock_conv` 宽度零填充 `W=1→16`，覆盖 stock conv 路径；`N≤64` 对照已由既有 Q47 工具覆盖（`M=4,K=64,N=32`），不重复真机。
- Oracle：f32 逻辑 MatMul 舍入 f16 为期望（NumPy fp64 复核差 0）；另报 f16 操作数 f32 累加参考（两者 max_abs 差 9.5e-4）。验收 **Path C**：`max_abs <= 0.02 + 0.02*max(|ref|)`（limit `0.086696`）。

## 工具与主机证据
- 新增 `tools/xmnpu_dev_verify_gemm_oc.py`（复用 `xmnpu_dev_verify_gemm_conv.py` 辅助，不改共享文件）、`tools/test_xmnpu_dev_verify_gemm_oc.py`（18 项；fake adb 覆盖 BLOCKED/单窗 PASS/数值错/runner rc/runner sha 门/FROZEN/清理/证据目录拒绝）。
- `tools/mlvenv/bin/python tools/xmnpu_dev_verify_gemm_oc.py --out-dir /tmp/oc_verify` → EXIT 0，`HOST / OFFLINE PRECHECK: PASS`；`tools/mlvenv/bin/python tools/test_xmnpu_dev_verify_gemm_oc.py` → `18 tests OK`；旧工具测试 15/15 OK。
- 路径检查：legacy 3 节点（2×copy2d + 1×conv `H=4,W=16,C=256,OC=128`，`conv_width_pad=1`、`conv_stock=1`、`gemm_fused_conv=1`，逻辑 `W=1`）；plan 1891B sha `cf3a1b83…94d8`，conv ELF 5168B sha `1c11d990…a5e8`，demo ELF 2600B sha `0721c025…8d98`，const 69632B sha `5ac061e1…978f`。
- bundle manifest/preflight PASS；guard `plan/elf_conv/elf_demo/host` 全 PASS（waived 42/31/11；host 3 targets 0 violation；阈值/豁免未改）。
- 主机 interpret（`res.legacy_ir` 仿真）：max_abs `0.00136375` ≤ `0.08669617`，输出 `[4,128]`。
- 输入 `a.bin` 6144B sha `817ca59d…7299`（payload `ec958d1b…abe0`）；`y.expected.f16.bin` 1024B sha `a5834508…7cd0`；ONNX 131228B sha `930be8d7…79bc`。

## 建议单窗命令（未执行，待批准）
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ds_gemm_n128_verify"
tools/mlvenv/bin/python tools/xmnpu_dev_verify_gemm_oc.py --run-device --confirm-window \
  --timestamp 20261229_070000
```
- 默认 out-dir `artifacts/xmnpu/dev_verify_gemm_oc`；证据目录 `artifacts/xmnpu/dev_verify_gemm_oc/evidence_dev_verify_gemm_oc_20261229_070000/`（不提交；时间戳执行前可改）。自动流程：`adb devices` + `boot_id==26dedf3e-08ea-45fa-84f7-a615a0c1101a` + `su -c id` root 健康 → push 6 文件到 `/data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_oc_20261229_070000` → 设备内 `flock -n -x 0 .devlock`（30s）+ `timeout 30 xmnpu_kgraph_run`（锁内校验 runner sha `6cccfb7a…3986`/179896B，否则 RC 94/95）→ 仅 1 次执行 → pull 输出 → 误差比较 → 清理远端目录 → health after（boot_id/uptime/root）。
- 预期：`DEVICE WINDOW RESULT: PASS`（lock_acquired/sha_verified=true、runner_rc=0、compare ok、ulp_vs_expected=0）；证据含 `result.json/compare.json/health_*.json/runner.txt/stage/run.sh/sha256sums.txt`。
- 风险/回退：不写系统分区、不重启；失败打印 `BLOCKED`（不执行）或 `FROZEN`（已执行但异常）即停，不重试不变体；恢复仅 `rm -rf` 远端该 tag 目录；仅新增文件，回退 = revert 提交。
- 需 lead 批准：① 批准单窗执行；② 时间戳（建议 `20261229_070000`（执行前可改））；③ 确认 runner pin 与 boot_id 仍为当前值；④ 确认证据 out-dir 位置。
