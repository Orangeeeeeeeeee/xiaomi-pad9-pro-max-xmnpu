# P4 Route A stock GEMM OC>64 flatten / batch 真机验证工具（Q66 预审落地）

- 任务/分支：`ds/p2-gemm-flatten-batch-verify`（基线 main `a3abcc0`/R125）；仅新增工具/测试/本笔记，**未触设备（无 adb/su），未执行 `--run-device`**。
- 新增：`tools/xmnpu_dev_verify_gemm_flatten_batch.py`、`tools/test_xmnpu_dev_verify_gemm_flatten_batch.py`。
- 目的：为 Q61 宽填充修复（`tools/xmnpu_lowering.py` `_emit_gemm_stock_conv`）的另外两个 call site（flatten / batch）提供与 `xmnpu_dev_verify_gemm_oc.py` 同协议的离线预检 + 单窗设备执行器；不改 lowering/guard/内核/验收。

## 形状与 golden（seed=20261229，独立复算，与 Q66 全部一致）

- flatten：`x[1,C,4,4]`(NCHW, normal)→Reshape `[1,K]`→MatMul `w[K,128]`(normal/√K)→`y[1,128]`，K=C·16；默认 C=32，`--flatten-c 64` 可选。物理 f16 输入为 NHWC `[1,4,4,C]`（push 即此字节序）。
- batch：`a[2,4,64]`(normal)→MatMul `w[64,128]`(normal/√K)→`y[2,4,128]`；共享 rank-2 B 权重，单条 3D MatMul。
- oracle（Path C）：f32 模型输入按 k 升序 fp64 显式累加→舍入 f32→f16 字节；判据 `max_abs <= 2e-2 + 2e-2·max|ref|`；ULP 仅诊断（f16 操作数参考误差同时报告）。
- 复算对照（输入 payload / golden f16）：
  - flatten C32：`81043485ad73…`(1024B) / `dd0dfa9d…`(256B)，w_f16 `78dcb8d5…`
  - flatten C64：`724a2bfe3eb4…`(2048B) / `8ceb0b40…`(256B)，w_f16 `357014f3…`
  - batch：`bc4df340895b…`(1024B) / `3c4774d0…`(2048B)，w_f16 `c9fb29cf…`
- Q66 差异：Q66 记 batch 输入 payload 为 2048B，实际 `[2,4,64]` f16 为 1024B（按 `bc4df340…` 复算确认，系预审笔误）；其余哈希/舍入误差（5.8e-4/9.4e-4/9.7e-4）一致。

## 主机路径（默认，不触 adb）与实测 lowering 几何

- 流程：ONNX→公开 API `compile_model(precision='f16')`→几何/路径/guard 合同→`xmnpu_graph_compiler.interpret`（Path C）→`export_runtime_bundle`→显式 guard（plan/elf_conv/elf_demo/host）→`host_summary.json` + sha256。
- 实测几何（与下发预期一致）：
  - flatten C32/C64：3 节点 `copy2d/conv/copy2d`；conv H=4,**W=19**,C=C,OC=128,**KH=KW=4**,pad=0，`conv_width_pad=1`，logical OW=1→OW2=16；`conv_stock=1, gemm_fused_conv=1, conv_convgen=0, conv_row_split=0, copy2d=2, emitted=3, output_rank_2=1`。
  - batch：10 节点（每批 5 个 copy2d/copy2d/conv/copy2d/copy2d）；每批 conv H=4,**W=16**,C=64,OC=128,**KH=KW=1**,pad=0，`conv_width_pad=2`；`conv_stock=2, gemm_fused_conv=0, matmul_batch_nodes=1, copy2d=8, emitted=10, output_rank_3=1`。
- 默认 host 实测（`artifacts/xmnpu/dev_verify_gemm_flatten_batch/<tag>/`，gitignored；工具内记录全部 sha/大小/scratch/节点）：
  - batch：plan 5212B `128d79f6…f83797`；模型 32944B `ec7c0741…2fa4bf`；const×2 payload 16384/buf 20480 sha `c9c90792…`；输入 padded 5120B `9475b70b…`；scratch 8 个（xinb/cwidth/convphys/bout ×2，4096/12288/20480/4096）；interpret max_abs=1.380e-3（limit 8.002e-2）；guard PASS waived plan=42/elf_conv=31/elf_demo=11。
  - flatten C32：plan 1911B `4c1bd1bf…fa249`；模型 262383B `779c73a9…`；const payload 131072/buf 135168 `5356cde4…`；输入 padded 5120B `ebcaf369…`；scratch cwidth 8960/convphys 8192；interpret max_abs=8.812e-4（limit 8.264e-2）；guard 同上 waived。
  - flatten C64（可选）：plan 1915B `47502496…17b52`；const payload 262144/buf 266240 `8c6765d1…`；输入 padded 6144B `408e9c1a…`；scratch cwidth 13824/convphys 8192；interpret max_abs=1.297e-3（limit 6.988e-2）；guard 同上。
- 共享夹具：2 ELF `convSplitHW.elf` `1c11d990…`(5168B)、`demo_add_f16_copy.elf` `0721c025…`(2600B)；`plan` 与 bundle plan sha 一致；bundle manifest `ok/issues=[]`、inputs/outputs dtype/shape/buffer 与期望一致。
- geometry guard 实测：接受 `(4,19,C,128,4,4,0)`、`(4,16,64,128,1,1,0)`（OW=16）；拒绝未填充 `(4,4,C,128,4,4,0)`、`(4,1,64,128,1,1,0)`（OW=1，提示 pad 到 OW2=16）。

## 设备单窗（仅实现，未执行）

- 双单窗分别执行：`--shape batch` 与 `--shape flatten`（各自独立 timestamp/目录/证据），建议 **batch 先、flatten 后**；`--run-device` 必须 `--confirm-window`，缺确认 exit 3 且不建目录、不调 adb。
- 协议沿用 OC 工具：`.devlock` + `flock -n -x 0` 有界等待 30s + 锁内 runner sha256 门（缺失 94/不符 95/通过 `RUNNER_SHA_VERIFIED=1`）+ `timeout 30` + `--in-file/--out-file`（runner 默认 `iters=1`，与 OC 工具一致不传 `--iters/--timing`）；execute 前校验 lock/runner sha/健康（adb 在线、`uid=0`、boot_id=`26dedf3e…`）；单次执行无重试，失败写 `FROZEN.json`，设备不可用写 `BLOCKED.json`；execute 后检查健康与 boot_id/uptime/root 迁移；无论成败 `rm -rf` 本次唯一 remote 目录；证据含 run/health/compare/cleanup/sha256sums。
- remote 目录：`/data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_{batch,flatten}_YYYYMMDD_HHMMSS`；stage：plan、2 ELF、`input.bin`、`const_0.bin`(+batch `const_1.bin`)、`run.sh`。
- `evaluate_output` 按形状参数化（flatten 取前 256B `[1,128]`；batch 取前 2048B `[2,4,128]`，忽略 4096B buffer 尾部），Path C 判据 + ULP 诊断；验收仍为：lock_acquired/sha_verified=true、runner_rc=0、max_abs≤limit、finite/size_ok、无健康迁移、cleanup rc=0、无 FROZEN/BLOCKED。

## 自测与回归（worktree，`tools/mlvenv/bin/python`）

- 新测试：`tools/test_xmnpu_dev_verify_gemm_flatten_batch.py` **36/36 PASS**（Helper 8 / Host 10 / Device 18；fake adb；含默认 host 路径不触 adb、无 confirm 拒绝、sha 缺失/不符/未验证、timeout、锁未获取、wrong output、健康 blocked、boot_id 迁移 FROZEN、evidence 目录拒绝重写、cleanup）。
- 主机关测：`--shape batch`、`--shape flatten`、`--shape flatten --flatten-c 64` 均 `HOST / OFFLINE PRECHECK: PASS`（rc=0，未触设备）。
- 回归：`test_xmnpu_gemm_oc_bundle.py` 23/23；`test_xmnpu_dev_verify_gemm_oc.py` 18/18；`test_xmnpu_guard.py` 214/214；`artifacts/xmnpu/qa/run_local_tests.py` 26/26（worktree 缺 gitignored 夹具 `tools/fsr4/tests`、`tools/npu/out`，临时只读 symlink 到主仓后跑，已删除）；`git diff --check` 干净。
- 说明：工作树 `tools/mlvenv`、`artifacts` 为 gitignored 只读 symlink（指向主仓），提交前保留自测用、未入库。

## 已知限制 / 待批准

- 未在真机验证 W=19 非对齐输入读 + KW=4 全窗（flatten 主风险）与 batch 子缓冲/plan 重命名别名；主机 interpret 仅证明数值/布局，不能替代设备数值。
- flatten 仅支持方窗 H=W=4、N=1、C=32/64；batch 固定 B=2,M=4,K=64,N=128；不做重试/变体切换。
- 安全/审批（需 lead 明确批准后才执行设备窗）：① 单窗执行顺序（建议 batch 先、flatten 后；不请求单窗双执行）② timestamp ③ runner pin `6cccfb7a…3986`/179896B 与 boot_id `26dedf3e…` 仍当前 ④ 证据 out-dir ⑤ 设备窗口期间无其他设备任务。
- 复现（仅主机；禁止加 `--run-device`）：
  - `tools/mlvenv/bin/python tools/xmnpu_dev_verify_gemm_flatten_batch.py --shape batch`
  - `tools/mlvenv/bin/python tools/xmnpu_dev_verify_gemm_flatten_batch.py --shape flatten`
  - `tools/mlvenv/bin/python tools/xmnpu_dev_verify_gemm_flatten_batch.py --shape flatten --flatten-c 64`
