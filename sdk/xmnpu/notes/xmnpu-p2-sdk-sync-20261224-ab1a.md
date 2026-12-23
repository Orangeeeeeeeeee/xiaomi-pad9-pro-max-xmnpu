# xmnpu P2 AB1a 增量 SDK 同步（2026-12-24 06:34）

> 触发：P2 GEMM 探针从 AB0（M=3,K=2,N=512，比较 6144 B）推进到 AB1a（M=8,K=1,N=512，A 窗口 T=9 4B
> uniform offset、2 描述符/4 参数，全 8 行 16384 B 有效），并完成 kc-guard3 独立复核登记、专用
> 单窗 runner、真机唯一单窗 PASS 与文档回填；同步根工作区变更到 `sdk/xmnpu/` 快照。
> 同步范围仅 `tools/` 顶层与 `notes/`；`artifacts/`、`models/`、ELF/plan/证据与二进制不随 SDK 同步。

## copied 12（root/SDK 逐文件 SHA-256 一致）

新增 tools 4：
- `tools/xmnpu_p2_gemm_ab1.py`（46,424 B，sha256 `524d34de0398dd16688723aa53db8e14ddceb0eef100000c5b19400233638793`）
- `tools/test_xmnpu_p2_gemm_ab1.py`（39,065 B，sha256 `8568d22c6e520b7b8e56f1755f636c40266975df6971b5f57fb822bcdae02e20`）
- `tools/xmnpu_p2_gemm_ab1_run.py`（18,669 B，sha256 `91661517a8e0b62ad48f6d2e3060a04599d7b2cf35164817c0cac0afb1e198de`）
- `tools/test_xmnpu_p2_gemm_ab1_run.py`（6,136 B，sha256 `f67d4326334f74c783edea69b674837cb7a23ad5c02ca6d6d2418c4f149c171b`）

变更 tools 2：
- `tools/xmnpu_guard.py`（595,226 B，sha256 `8b3022be1e79a79b3fc054b843580873bac95ed4ccf0d4defc86583fbb38f28d`）
- `tools/test_xmnpu_guard.py`（370,292 B，sha256 `3368c44088a482d557c1fa8249096a8473325cb8acf4a5644c67ad60fc63e23c`）

新增 notes 2：
- `notes/xmnpu-guard-review-gemm-ab1a.md`（15,379 B，sha256 `d0589cc1c282cd2c263d6afe46d0267909a1ac7ab2ed40ba4606e01827d81303`）
- `notes/xmnpu-p2-gemm-ab1.md`（29,279 B，sha256 `f42605320f6ee0c1f1c4d534e3cfb82653e3debd65a6edbb0a4750d92fc7e873`）

变更 notes 4：
- `notes/xmnpu-guard.md`（395,981 B，sha256 `b2b5481465eb803f0b5552a0dbbd71fa44a5cb197deb72d0e9ec008424267e28`，§9.63 真机回填）
- `notes/xmnpu-p2-gemm-next.md`（26,261 B，sha256 `393ec4ed1673384fe071c3047141136e5fe75336c7325a9f3d83cb71ef32429a`，进展补记）
- `notes/xmnpu-toolchain-status.md`（123,287 B，sha256 `057b66599335b4c2ca3ff59a50937a4dc48370d4bb349c761b02e0d8419a5abc`，§59）
- `notes/xmnpu-v1-acceptance.md`（61,095 B，sha256 `7ecd0da36f8f1ec3b3ad8155affea6163aae9f0d32c2f4b90874f0dd0eec0329`，06:32 校准）

## 状态与验证

- AB1a（M=8,K=1,N=512 f32）：`tools/xmnpu_p2_gemm_ab1.py` 生成并自检；产物
  `artifacts/xmnpu/p2gemm_static/ab1/` 6 文件（192 词 ELF 3,184 B sha `85a8761e…`、plan 511 B
  sha `af07251a…`、input `be6462bb…`、expected `086e8886…`、meta `f5161976…`、SHA256SUMS
  `2b9b8978…`）；`test_xmnpu_p2_gemm_ab1.py` 454/454。
- guard 独立复核登记（kc-guard3）：`gemm_probe_ab1a_f32`、`_ab1a_plan_node_check`、
  `PLAN_GEMM_AB1A_*` nonwaivable；登记前 26 条 policy-only strict error（2×d4c/06 + 24×d60，
  无新形式，无新增 waiver）。登记后 strict `PASS errors=0 waived=26`；`--no-waiver` 仍 FAIL 26。
- 真机唯一单窗 2026-12-24 06:29:10 PASS（专用 runner `tools/xmnpu_p2_gemm_ab1_run.py --run
  --confirm-window`，attempts=1、无重试、无变体切换）：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_ab1a_20261224_062910/`；out 16384 B，
  `out[0:16384]` sha `086e88862911a91bb6650878faecc4250eec0807a54f0139bebe98ab0a9f8c9f`
  == expected，8 行全部逐字节相等（`undefined_rows=[]`）；runner rc=0（0.104 s），health 前后
  ok、boot_id `26dedf3e…` 未变、uid=0、remote cleanup rc=0、无 FROZEN。
- 离线回归（2026-12-24 06:33 复跑）：guard 196/196、preflight 65/65、AB1a 454/454、AB1a run
  8/8、`xmnpu_p2_gemm_ab1_run.py --check` 为 `GUARD ... PASS (waived=26)` /
  `AB1a RUN PRECHECK: PASS`、registry 3/3、QA 26/26（36.1 s）。
- 边界：AB1b（M=8,K=7 累加）与 AB2（3 描述符/更大 K）未实现/未验证；Gate M2 仍未达；
  SDK 无 `models/`、`artifacts/`、ELF/plan/evidence，模型/探针资产需回根工作区。

## 同步后终版

- **223 tools / 206 篇 notes**（notes/ 209 文件），全 SDK 1,306 文件 / 约 294.9 MB（含本记录与
  `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md` 更新）；已清理 `__pycache__`。
- 仅根仓库（不入 SDK）：根 `README.md`、`models/`、`.github/`、`artifacts/`、ELF/plan/evidence。
