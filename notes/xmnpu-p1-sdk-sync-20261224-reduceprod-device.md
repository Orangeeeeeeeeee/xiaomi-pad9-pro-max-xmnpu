# xmnpu P1 ReduceProd 唯一真机单窗 SDK 同步（2026-12-24 17:15）

## 1. 范围与结论

- Round 24：`ReduceProd(x[1,2,3,5] f32, axes=[2,3], keepdims=1) → y[1,2,1,1]` 编译 f16，
  冻结 plan 6,310 B（17 nodes / 22 edges / 20 buffers），3 个既有 stock ELF，无新 ELF/guard/waiver。
- 唯一真机单窗 **PASS**：`SINGLE-WINDOW REDUCE: PASS`，attempts=1、retry=false、variant_switch=false；
  out 4,096 B（前 32 B 逻辑 f32 输出）finite，`max_abs=9.956955909729004e-05`
  （atol/rtol 0.02）；runner rc=0（0.114 s）；健康 boot_id 未变、root 保持、uptime 单调、cleanup ok、无 FROZEN。
- 证据：`artifacts/xmnpu/p1_reduce_static/evidence_reduce_prod_20261224_170940/`
  （remote `/data/local/tmp/fsr4_npu/xmnpu/p1_reduce_prod_20261224_170940`）。
- 独立复核 kc-guard3 task-27：**PASS、无阻断**，7 项 LOW 非阻断；远端 runner 实测
  sha256 `ae37d85af7f25167094d3710db9df04b2908f7554603f44238d6fa18001cf50c`（171,072 B，已审版本）。
- 边界：仅此冻结 case（rank-4 NCHW f16、axes `{2,3}`、keepdims=1、指定 shape/输入）；
  其他 axes/单轴/keepdims=0/Prod 其他形态、性能、f16/int8 通用化未验证。
  既有 AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 纯 VMEM 边界、
  CT16 与 ReduceMean 各仅其冻结 case，均不变。

## 2. 同步文件（root → `sdk/xmnpu/`，逐字节一致）

| 文件 | 大小 | sha256 | 状态 |
|---|---:|---|---|
| `tools/xmnpu_p1_reduce_prod_device.py` | 41,223 | `c63014fd688e4c6fb7d454adc39906e0b4873d8d7813637d224946ab7984d740` | 新增 |
| `tools/test_xmnpu_p1_reduce_prod_device.py` | 28,257 | `1914e138f6af87fb738d583b56bb365f63054e1acc841846c5d871e07cd589eb` | 新增 |
| `notes/xmnpu-p1-reduce.md` | 11,524 | `1333cdc5ec1e683bd77aec242e35d2dc1cf21760380de1174185016a25ec2b2d` | 更新（§6） |
| `notes/xmnpu-p1-reduce-prod-device.md` | 4,612 | `3174c988ab81aee35c35ca1fcec0a27a9857058f22b7beef72e8affc5883eb8d` | 新增 |
| `notes/xmnpu-guard-review-reduceprod-device.md` | 12,394 | `1e339c56036422dcd8fbaccc98bd84172096401ce01b09e976ce26b4ee5c08ff` | 新增（独立复核） |
| `notes/xmnpu-toolchain-status.md` | 170,188 | `b1cfdae2b98222e6e76e64036b479509009b724e67d6a85bbb0de6d6d30e772e` | 更新（§78） |
| `notes/xmnpu-v1-acceptance.md` | 80,325 | `717d222f92d2183b2c756a975a7679885b1d404ef7e3f29f1064e73665c8666d` | 更新（17:10 口径） |
| `notes/xmnpu-p1-sdk-sync-20261224-reduceprod-device.md` | 本文 | — | 新增同步记录 |

- 无其他工具/ELF/guard 改动；`tools/xmnpu_compile.py` 自上轮同步后未变。
- 同步产物：增量 2 工具 + 3 新 notes（含本文）、更新 4 篇 notes（含 README/SDK 文档同步）。

## 3. 验证证据

- 主机测试（最终变更后）：`test_xmnpu_p1_reduce_prod_device.py` 35/35（mock-only，1.219 s）、
  `test_xmnpu_lowering.py` 117/117、`test_xmnpu_ir.py` 34/34、`test_xmnpu_compile.py` 30/30、
  `test_xmnpu_guard.py` 209/209、`test_xmnpu_preflight.py` 65/65、
  `test_xmnpu_robustness.py --no-write` 40/40、QA 26/26（35.4 s）。
- 静态门：plan signature 与 `_expected_plan_signature()` 一致（17 nodes/22 edges/20 buffers，
  `in_x` 4,576 B、`v_y` 4,096 B）；guard strict `errors=0/warnings=0/infos=0 waived=88`；
  preflight `targets=1 (plans=1 elfs=3) unwaived=0 waived=88`；9 个 PINNED 文件逐一匹配，
  `meta.json` 仅语义校验不在 PINNED。
- 设备证据细节：见 `notes/xmnpu-p1-reduce-prod-device.md`；
  `out_v_y.bin` sha256 `21a6373dc91f867bd882a56100e49cc3b2d828822a6ab14a3e34811f2760de8c`，
  `result.json` sha256 `7af04b1b509f9f4a13da9479b325aa9d94c5c3834af66615f7d4cac1467ac387`。
- 同步后复核：增量文件 `cmp` 逐字节一致；`find sdk/xmnpu -type f ! -path '*/__pycache__/*'`
  无 `__pycache__`；SDK 元数据计数在 docs 更新后重新计算。

## 4. 文档与计数

- 更新：`README.md`（P1 ReduceProd 真机单窗 + 篇数/同步段）、`sdk/README.md`、
  `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/xmnpu/notes/xmnpu-p1-reduce.md` 等。
- 同步后 sdk/xmnpu 元数据（文件/字节计数以本次实测为准，见 README 与 CHANGELOG）：
  - `tools/`：247 个 .py（含本快照）；`notes/`：246 篇 .md（含本文）；
  - `sdk/xmnpu` 总文件：1,370（增量 2 工具 + 3 新 notes）。
- SDK 旧条目保留为历史，不回改；本轮为最新快照。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_p1_reduce_prod_device.py --check
# 如需真机（仅复核/用户授权后、持锁且唯一窗口；不得重试失败窗口）：
# tools/mlvenv/bin/python tools/xmnpu_p1_reduce_prod_device.py --run --confirm-window
```

## 6. 未决/后续

- Round 24 收尾仅余：文末计数/README 与 SDK docs 实测更新、最终 `git diff`、本地 commit。
- 更高层未达项见 `notes/xmnpu-v1-acceptance.md` §0 与总计划 `xmnpu-p1/p2/p3`；
  不将本单窗外推为通用 ReduceProd/性能/其他 dtype 达成。
