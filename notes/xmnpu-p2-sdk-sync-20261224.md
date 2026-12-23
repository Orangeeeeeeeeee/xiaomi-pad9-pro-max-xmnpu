# xmnpu P2 GEMM 探针增量 SDK 同步（2026-12-24 05:31）

> 触发：P2 GEMM 真机探针本轮从 S1i（8 行独立逐行乘积）推进到 AB0（真实 M=3,K=2,N=512 f32 预打包 A），
> 并完成 guard 登记、真机单窗与文档回填；同步根工作区变更到 `sdk/xmnpu/` 快照。
> 同步范围仅 `tools/` 顶层与 `notes/`；`artifacts/`、`models/`、ELF/plan/证据与二进制不随 SDK 同步。

## copied 21（root/SDK 逐文件 SHA-256 一致）

新增 tools 6：
- `tools/xmnpu_p2_gemm_ab.py`（39,893 B，sha256 `0da4447a654ba7ecd794f1d8b03a91f8033a8c8a3af232e36a6e86d13caf1a6c`）
- `tools/xmnpu_p2_gemm_ab_device.py`（14,500 B，sha256 `83a398b0dcc6dc267fcd88f9c6e7f6be4061b8ca76bf6365fd76bac4060e31f6`）
- `tools/xmnpu_p2_gemm_ab_run.py`（15,572 B，sha256 `2322baf804a4ce0fac8ed46cb6b84e77d7bb078de04770f8c83a9e1a64d38f02`）
- `tools/test_xmnpu_p2_gemm_ab.py`（26,001 B，sha256 `c0ff3195e397f2db0449824e096f1fd589f8cc43101bc87af991667f2c096909`）
- `tools/test_xmnpu_p2_gemm_ab_device.py`（10,399 B，sha256 `c827d9014c00b1d67b8d1514f2c1ca0cb378fee6f74f5b5826419d1b4bd1e1e8`）
- `tools/test_xmnpu_p2_gemm_ab_run.py`（5,331 B，sha256 `2dcf2ba57096f843b0b90eabb1a22b44bd378bf7a4fb0b4bd69b54b9d137607a`）

变更 tools 6：
- `tools/xmnpu_guard.py`（579,860 B，sha256 `e16373d8e3c26bc51986c51b1bdb344a76d36cf493027ebbe29c922912089d02`）
- `tools/test_xmnpu_guard.py`（360,186 B，sha256 `7e854e720daf49e9b1c36a424f44a30b7eb1616938a2433d1245ef8835b91bf3`）
- `tools/xmnpu_p2_gemm_static.py`（122,624 B，sha256 `4097cfafaee62b73009019261a43cfbfbfac04823613d8d6a45fd568b8001700`）
- `tools/test_xmnpu_p2_gemm_static.py`（138,940 B，sha256 `0a63d82cef14f18341ee46122a0d2c29a232faeabec61c46d955323c5bac7b95`）
- `tools/xmnpu_p2_gemm_static_device.py`（60,060 B，sha256 `0a200b413baac6ac7d02367d324f0be8ae9a6e4fc2ca3eee02fd55710c4a9397`）
- `tools/test_xmnpu_p2_gemm_static_device.py`（59,141 B，sha256 `2ac07b24259857584644580499029f7718f12e4358b05b8c10acbd762046cc81`）

新增 notes 5：
- `notes/xmnpu-guard-review-gemm-s1i.md`（10,982 B，sha256 `efe79e68a2445754f9ae02d208559814a7b93511fbcc9e9cb8fd8b9155213f7f`）
- `notes/xmnpu-p2-loop8-analysis.md`（30,454 B，sha256 `e288509ffa9c79666173f098aada96afe51d0efb01a2d4a25dbfec6d769c0e99`）
- `notes/xmnpu-p2-gemm-next.md`（26,020 B，sha256 `2555382087a4e4bc9a2ab5549416702063c3e19c39733dd60a55a5218a78405e`）
- `notes/xmnpu-p2-gemm-ab.md`（33,445 B，sha256 `8cd51f58dc4e6ae9c043af75d7c9d4fccfa625ab68e316791561c30d8b623a64`）
- `notes/xmnpu-guard-review-gemm-ab0.md`（13,949 B，sha256 `cce535d730985a689fa5206a62db6166074257edde515b8013d79d97c6e15ae6`）

变更 notes 4：
- `notes/xmnpu-guard.md`（391,564 B，sha256 `c6c8f97998d3a51f8c8e15a12d6710be6c5674aef417cad58f6dcf3e8e806e09`）
- `notes/xmnpu-p2-gemm-static.md`（113,920 B，sha256 `96c637348992aab291954f342371e4139d64497eb66a5e0ec82844fe82cc6c07`）
- `notes/xmnpu-toolchain-status.md`（120,843 B，sha256 `da7b4a2d2173796b85fcd37cb8306485f720abd61350cbe509a124737f9beed3`）
- `notes/xmnpu-v1-acceptance.md`（60,757 B，sha256 `c6b84a0c45dc80cf148904c92bed97a58e2c9ec51020150f453a169095474719`）

## 状态与验证

- S1i（8 行独立逐行乘积探针）：真机单窗 2026-12-24 04:50:10 PASS，`evidence_s1i_20261224_045010`，out 16384 B sha `ff0d6581…`；非 A·B 点积 GEMM。
- loop8：`notes/xmnpu-p2-loop8-analysis.md` 记录 REJECT（d00/count 风险），仍 fail-closed、device NOT RUN。
- AB0（真实 A·B M=3,K=2,N=512 f32）：guard 登记（`gemm_probe_ab0_f32`、19 policy-only waiver）；真机唯一单窗 2026-12-24 05:23:43 PASS，evidence `artifacts/xmnpu/p2gemm_static/evidence_ab0_20261224_052343/`；out[0:6144] sha `c49be999…`==expected，runner rc=0（0.108 s），attempts=1，health/boot/cleanup ok。rows3..7 未定义、未比较；Gate M2 仍未达，AB1a/AB1b 待后续。
- 回归（离线，无设备）：guard 192/192、preflight 65/65、AB0 250/250、AB0 device 66/66、AB0 run 6/6、gemm static 1145/1145、gemm static device 74/74、registry 7/7、QA 26/26（34.9 s）；`xmnpu_p2_gemm_ab_device.py --check`（不 skip-guard）PASS。
- 同步后终版：**219 tools / 203 篇 notes**（notes/ 206 文件），全 SDK 1,299 文件（含本记录与 SDK 文档更新），约 294.8 MB；`__pycache__` 已清理。根 `README.md`、`models/`、`.github/`、`artifacts/` 与二进制不随 SDK 同步。
