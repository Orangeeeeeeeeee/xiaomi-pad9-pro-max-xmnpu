# Route A stock GEMM OC>64 (N=128) 真机单窗结果

- 执行：2026-12-29 05:20 (+0800)，唯一单窗 `dev_verify_gemm_oc_20261229_070000`；工具/测试基线 commit `3d7294c`，未改验收/阈值/豁免/AGENTS。
- 形状：`M=4,K=256,N=128`，ONNX MatMul f32 导出、f16 运行时，固定 seed `20261229`；OC=128>64 触发 Q61 宽度零填充（conv 节点 `W=16`、`conv_width_pad=1`、逻辑 `W=1`）。
- 命令：`tools/mlvenv/bin/python tools/xmnpu_dev_verify_gemm_oc.py --run-device --confirm-window --timestamp 20261229_070000`（worktree 内用主仓 venv 绝对路径）。
- 结果：`SINGLE-WINDOW DEV VERIFY: PASS`，`EXIT=0`，单次执行、无重试/无变体切换；`lock_acquired=True`、`sha_verified=True`、`runner_rc=0`、`adb_rc=0`、`failed_at=None`、无 FROZEN/BLOCKED。
- 健康：before/after 均为 uid=0(root)、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变；uptime 955800.37→955800.83s；健康 transition 为空。
- runner：`/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run`，sha256 `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`（179896B，锁内校验）；runner elapsed 0.131s。
- 输出：`y.bin` 4096B sha256 `cb417440f5e6339047b31788167247edee4dff03069278da9df9f001cacc023d`；payload 1024B sha256 `f36e645d81b6eddb46eb031c6cd41d8e4b63e9ca649d4d24a8f642485ba2307c`。
- Path C 比较：相对 f32 逻辑参考 `max_abs=0.0013637542724609375`（limit `0.0866961669921875`）PASS；相对 f16 操作数参考 `max_abs=0.0008161067962646484`（limit `0.08668801307678223`）PASS；`size_ok=true`、`finite=true`。与主机 interpret 的 max_abs 完全一致。
- 严格 ULP（相对 expected f16）：`max=64`，512 元素中 `count_gt_1=97`、`count_gt_2=57`、`within_2=455`；仅诊断，本验收按 Route A Path C `atol/rtol=2e-2`。
- 清理：`cleanup rc=0`，远端 `/data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_oc_20261229_070000` 已移除；无系统分区写入/无重启/无遗留。
- 证据：主仓归档 `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/`（与 ds 工作树证据逐字节一致，`sha256sums.txt` 全 OK）；含 result/compare/health/guard/manifest/stage 等。
- 结论：Q61 `OC>64` 宽填充 stock GEMM 路径在上述单形状上获得一次真机 PASS，且与主机仿真逐位复现一致；不改变 Gate M2/验收判定，不宣称通用 GEMM 完成。残余：仅 1 个形状/1 次单窗；Path C 2e-2 与严格 ULP 口径差异仍待用户/lead 裁决；K≥8177（split-K）、f32 API 静默 f16、CLI 默认 f32 需显式 `--precision f16` 为已知未改项。
