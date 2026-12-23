# xmnpu P2 AB1b 增量 SDK 同步（2026-12-24 07:22）

> 触发：P2 GEMM 探针从 AB1a（M=8,K=1,N=512，A 窗口 T=9 4B uniform offset、2 描述符/4 参数，全 8 行 16384 B）
> 推进到 AB1b（M=8,K=7,N=512 f32 静态顺序累加，576 词；A 窗口 rows0..6=B、row7 为 A 标量 k-major；
> 全 8 行 16384 B），并完成 kc-guard3 独立复核登记、专用单窗 runner、真机唯一单窗 PASS 与文档回填；
> 同步根工作区变更到 `sdk/xmnpu/` 快照。
> 同步范围仅 `tools/` 顶层与 `notes/`；`artifacts/`、`models/`、ELF/plan/证据与二进制不随 SDK 同步。

## copied 13（root/SDK 逐文件 SHA-256 一致）

新增 tools 4：
- `tools/xmnpu_p2_gemm_ab1b.py`（55,419 B，sha256 `8a7e6c5887228762d26d8c537e9e2801d9ceb5cc44102de8902029b92cb07ba1`）
- `tools/test_xmnpu_p2_gemm_ab1b.py`（30,013 B，sha256 `29eaf72333a876453d60e30ddd7cc790c667bc32104058130d4ba68fdf928703`）
- `tools/xmnpu_p2_gemm_ab1b_run.py`（18,823 B，sha256 `2dbc9ac3b97869e0f586f56b409c34443eb1d87d98cfe3623f559ef4f18c7946`）
- `tools/test_xmnpu_p2_gemm_ab1b_run.py`（6,872 B，sha256 `55ae21a3030c2d72838bedd1c4faec32a1591424a4ccaed1d8ce9ba0f9a36b89`）

变更 tools 2：
- `tools/xmnpu_guard.py`（612,027 B，sha256 `106c229ebf4f6e028e6fe6cff7d6d6bcc4407044191b977269f5dc5270622ed5`，§9.64 AB1b 登记）
- `tools/test_xmnpu_guard.py`（380,996 B，sha256 `a24f873e3f74bc27d684c556d941f280af55eb4e5fed701988146f11b6dce5f0`，guard 200/200）

新增 notes 2：
- `notes/xmnpu-guard-review-gemm-ab1b.md`（11,585 B，sha256 `d90e3e268143b369fca05b825423528b0723c6ed327570035495e4ab4e048ab3`）
- `notes/xmnpu-p2-gemm-ab1b.md`（41,284 B，sha256 `36ecd9964b1fe6c5263acc6bc16c90e5613006a083e9a74c1fa79eeacb4dec97`）

变更 notes 4：
- `notes/xmnpu-guard.md`（400,438 B，sha256 `49f2bb202a4617d777ea88f25a5f6a4f4b30f6e4167693e5f9b4e905b3248fec`，§9.64 真机回填）
- `notes/xmnpu-p2-gemm-next.md`（26,698 B，sha256 `b7176c16753a6ce5a202ec8c3727e9ed94f7ed4a0b2074e0a0c932780d02e3c5`，07:13 进展补记）
- `notes/xmnpu-toolchain-status.md`（126,042 B，sha256 `1c4f703fce6f4668bbfd6ac332bfc66139fd494c320b72ce2ad3d136667e4e9c`，§60）
- `notes/xmnpu-v1-acceptance.md`（61,428 B，sha256 `b259e8c058c9a13fccbcf9463acd1e0d5ed28f8e8894dd8f182b7db09751183b`，07:20 校准）

## 状态与验证

- AB1b（M=8,K=7,N=512 f32）：`tools/xmnpu_p2_gemm_ab1b.py` 生成并自检；产物
  `artifacts/xmnpu/p2gemm_static/ab1b/` 6 文件（576 词 ELF 6,256 B sha `6ee0522e…`、plan 520 B
  sha `32f90eb3…`、input 16,384 B sha `3a373d15…`、expected 16,384 B sha `2d33285c…`、
  meta 47,385 B sha `7cfb50f1…`、SHA256SUMS 470 B sha `042d7618…`）；`test_xmnpu_p2_gemm_ab1b.py`
  342/342。约定：576 词、8×61 groups；A 窗口在 `0x3800+4*(8k+m)`（k-major，rows0..6=B、row7=A），
  row7 每步 `mul`→`add` 顺序累加、无 FMA、末尾 8×a20 T=8/store wait 0x7000；非性能测量。
- guard 独立复核登记（kc-guard3）：`gemm_probe_ab1b_f32`、`_ab1b_plan_node_check`、
  `PLAN_GEMM_AB1B_*` nonwaivable；74 条 policy-only strict error（2×d4c/06 + 72×d60，无新形式，
  无新增 waiver）。登记后 strict `PASS errors=0 waived=74`；`--no-waiver` 仍 FAIL 74。
- 真机唯一单窗 2026-12-24 07:13:24 PASS（专用 runner `tools/xmnpu_p2_gemm_ab1b_run.py --run
  --confirm-window`，attempts=1、无重试、无变体切换）：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_ab1b_20261224_071324/`；out 16,384 B，
  `out[0:16384]` sha `2d33285ca8dad5f53beb4c990879bf5eee4283efe792efeb88e9dc4e25d3f565`
  == expected，8 行全部逐字节相等（`undefined_rows=[]`）；runner rc=0（0.118 s），health 前后
  ok、boot_id `26dedf3e…` 未变、uid=0、remote cleanup rc=0、无 FROZEN。
- 离线回归（2026-12-24 07:18–07:20 复跑）：guard 200/200、preflight 65/65、AB1b 342/342、AB1b run
  9/9、AB0 250/250、AB0 device 66/66、AB0 run 6/6、AB1a 454/454、AB1a run 8/8、gemm static
  1145/1145、gemm static device 74/74、registry 7/7、e2e 29/29、e2e registry 3/3、noncnn 52/0、
  noncnn device mock 13/13、QA 26/26；`xmnpu_p2_gemm_ab1b_run.py --check` 为 `GUARD ... PASS
  (waived=74)` / `AB1b RUN PRECHECK: PASS`。
- 边界：AB1b 仍是最小静态探针（K≤7、f32、预打包 A）；更大 K、AB2（3 描述符/动态 gather）、
  f16/int8、性能与 Gate M2 未达；`loop8` 仍 fail-closed、device NOT RUN；SDK 无 `models/`、
  `artifacts/`、ELF/plan/evidence，模型/探针资产需回根工作区。

## 同步后终版

- **227 tools / 209 篇 notes**（notes/ 212 文件），全 SDK 1,313 文件 / 约 295.1 MB（含本记录与
  `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md` 更新）；已清理 `__pycache__`。
- 仅根仓库（不入 SDK）：根 `README.md`、`models/`、`.github/`、`artifacts/`、ELF/plan/evidence。
