# xmnpu 集成 QA（task-32，2026-12-18 14:10）

范围：① 全部 `test_xmnpu_*` 本地检查修复到全绿；② 真机抽测各 kernel 家族与 FSR4 端到端脚本；③ README / toolchain-status / SDK 快照一致性审计清单。

## 0. 结论

- **本地 26/26 PASS**（34–35s；`tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py`），修 2 处**测试内过期断言**（不改共享库语义，见 §2）。
- **真机抽测 18 项全部 PASS**（设备总耗时 ~2min；脚本自动持 `.devlock`，只在 `/data/local/tmp/fsr4_npu` 与 `/tmp` 写入，未动任何系统分区；见 §3 与 `artifacts/xmnpu/qa/device/`）。
- 文档审计：README/status 的过期点与同步缺口已列成清单（§4），工作区已做最小必要修复（README 顶部 QA 状态块 + 快速命令；status 标题/§2/§15）；其余整段改写与 SDK 清理留给 lead 定稿。

产物：`artifacts/xmnpu/qa/{run_local_tests.py,results.json,run.log,logs/,run_device_smoke.sh,device/}`。

## 1. 本地 QA

驱动 `artifacts/xmnpu/qa/run_local_tests.py`（四并发，每测超时独立、日志落 `logs/<name>.log`，结果 `results.json`；`started`/`elapsed_s`/`tests[{name,cmd,note,rc,elapsed_s,ok,timeout,tail}]`）：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

- 名单 26 个 = `tools/test_xmnpu_*.py`（27 个）去掉 `test_xmnpu_graph_tile.py`（默认连 adb，需 `--serial`，只在真机冒烟跑）。`test_xmnpu_onnx_*` 本地跑用 `--local-only`；`test_xmnpu_conv_graph.py` 默认即本地。
- 首轮 24/26，失败 2 项 & 根因：
  1. `test_xmnpu_exactconv.py` L187–189 断言 A 缓冲恒 `n_pix*C*2`，但单 phase（p9/p13 的 `phase=2` spec）A 只含半份 phase → 按 spec 实际字节数断言。修后 `test_geometry_and_elf`+typecheck 5/5 PASS。
  2. `test_xmnpu_fsr402_body.py::expected_op_counts` 固化的 FNB 节点数按 `l1_split=False` 算；`body_e2e` 现为 480x360 引入 `l1_split = oc1>64`（修复 1x1 conv OC>64 且 W%16==8 的行切片 bug），p7/p8 节点数 482→1749 系列变化。改为按当前 `_fnb_plan_shapes` 推导节点数（含 l1_split 分支）；修正后 8 pass PASS（5.3s）。
- 第二轮及真机后复跑均 **26/26 PASS**（~35s）。各测试单独耗时见 `results.json`；较慢：fsr402_fast 33s（1080p 静态+本地链）、fsr402_full 19s、fsr402_exact_ct2d 14s、fsr402_scale 10s、exact_e2e 4.8s、fsr402_body 5.3s。

## 2. 两处测试小修（仅测试文件）

- `tools/test_xmnpu_exactconv.py`：`test_geometry_and_elf` 校验 A 大小改为 `AP._phases_of(...)` 对应 phase 数 × `n_pix*C*2`（单 phase 时为一半）。
- `tools/test_xmnpu_fsr402_body.py`：`expected_op_counts` 用 `body_e2e._fnb_plan_shapes(...)` 推导 FNB 节点计数（l1_split 时 l1 拆 2×OC/2，节点数随 `oc1>64` 变化），并同步断言 `l1_oc_chunks`。

共享库（GC/runner/e2e 模块）未改动。

## 3. 真机抽测（2026-12-18 13:45–13:55）

环境：`adb -s 192.168.233.158:5555`；`su -c id` → `uid=0(root)`（ksu）；无遗留 `xmnpu_kgraph_run` 进程。**遵守约束**：不使用/不挂载系统分区，只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`。可复现脚本 `artifacts/xmnpu/qa/run_device_smoke.sh`。结果索引 `artifacts/xmnpu/qa/device/device_summary.json`，日志 `artifacts/xmnpu/qa/device/<name>.log`。

| 测试 | 关键参数 | 结果 | 设备耗时 | 备注 |
|---|---|---|---|---|
| test_xmnpu_dense_cvt.py | `--verify` | 30/30 PASS | 7s | dense f16/f32 内核 |
| test_xmnpu_elem.py | `--verify` | 18/18 PASS | 5s | elem 三内核（含 per-channel 两半量化） |
| test_xmnpu_phase.py | `--verify` | 37/37 PASS | 9s | phase interleave/deinterleave |
| test_xmnpu_conv_graph.py | 默认(真机) | 12/12 PASS | 5s | conv/tile 链 |
| test_xmnpu_gather_graph.py | 默认 | 8 PASS / 0 FAIL | 3s | gather 图节点 |
| test_xmnpu_graph_tile.py | `--serial ...` | 4/4 fnv64 OK | 1s | launch 0.988ms |
| test_xmnpu_onnx_conv.py | 默认 | 9/9 PASS | 4s | f16 Conv |
| test_xmnpu_onnx_groupconv.py | 默认 | 8/8 PASS | 3s | group conv |
| test_xmnpu_onnx_qconv.py | 默认 | 19/19 PASS | 6s | QLinearConv |
| test_xmnpu_onnx_gather.py | 默认 | 12/12 PASS | 5s | gather 融合 |
| test_xmnpu_onnx_slice.py | 默认 | 8/8 PASS | 2s | slice 融合 |
| test_xmnpu_fp8_quant.py | `--device --no-full-chain` | DEVICE: PASS | 1s | quant R=4 / dequant R=1,4 |
| test_xmnpu_exactconv.py | `--verify --verify-only synth` | 9 synthetic PASS | 3s | p3/p6 精确核 |
| test_xmnpu_exactconv.py | `--verify --verify-only real` | 1/1 PASS | 1s | 64x40 p0/p3/p6 0 mismatch |
| test_xmnpu_fsr402_exact_ct2d.py | `--verify` | 9/9 PASS | 40s | 320x240 p9/p11/p13 0 mismatch |
| test_xmnpu_fsr402_p0.py | `--verify --shape both` | PASS | 6s | 64x40 dev-vs-exact 129/10240；320x240 290/307200（见 p0 note） |
| test_xmnpu_fsr402_p36.py | `--verify` | ALL PASS 4/4 | 3s | dev-vs-local ≤1 LSB≤0.5% |
| test_xmnpu_fsr402_fast.py | `--verify --shapes 64x40` | ALL PASS | 4s | PSNR 47.87；dev_vs_host 26863 B（主路线 f16 舍入，非 bug） |

未在真机重跑的耗时项：`test_xmnpu_fsr402_full.py --verify --all`（480/640 exact 全链，kc-conv 13:55 已报 0 mismatch；单次约 2min+，arena 大）、`test_xmnpu_fsr402_scale.py --verify|--full-review`、`test_xmnpu_fsr402_fast.py --shapes 480x360,640x480,960x544`（13:34 已跑过 480/640/960 全 PASS；960x544 用最新 runner）、`test_xmnpu_fsr402_body.py --verify`、`test_xmnpu_fsr402_ct2d.py --verify`、`test_xmnpu_fsr4_fp8.py --device`（如支持）。建议 lead 择机补跑或接受已有记录。

## 4. 文档一致性审计清单

### 4.1 `sdk/xmnpu/README.md`（398 行，工作区已做最小修复）

- 标题仍“SDK 快照 2026-12-18 03:10”，顶部状态段停在 03:10 前（11 基础内核/29-29、CVT 5 内核/24-24、尚未实现 stride2/ConvTranspose、dwconv raw/f16 不可行、scatter 未做等），与 08:44–13:55 增补矛盾。→ **已在顶部加 QA 状态块**，注明“正文为按日期追加历史，最新以顶部块 + 最新增补 + `notes/xmnpu-integration-qa.md` 为准”。
- “目录”表缺：`xmnpu_kernels_elem.py`/`xmnpu_elem_ops.py`、`xmnpu_kernels_phase.py`/`xmnpu_phase.py`、`xmnpu_kernels_exactconv.py`/`xmnpu_exactconv_ops.py`、`xmnpu_fsr402_{p0,p36,ct2d,body,exact_e2e,exact_ct2d,full,fast,scale,review,e2e_demo}.py`、fp8 系（`xmnpu_fp8_quant.py`/`xmnpu_kernels_fp8.py`/`xmnpu_fsr402_fp8*.py`/`xmnpu_fsr4_fp8.py`）、onnx 测试、`artifacts/xmnpu/qa`。建议 lead 补表或注明“目录表为 03:10 基线，工具全表见 `tools/` 与 notes 索引”。
- “快速工具用法”：用 `python3`（系统 python3 无 numpy）→ 已改 `tools/mlvenv/bin/python`；路径统一为工作区布局（`artifacts/xmnpu/kernels/asm_kernels.elf` 等）；补充 `xmnpu_graph_compiler.py` 现支持 `--plan --expected --print-plan --find --emit-in-files --emit-elf`、runner `tools/npu/out/xmnpu_kgraph_run`、QA 驱动一行；并注明“以下命令在工作区根目录运行；SDK 内单独使用按 SDK 布局调整”。
- 旧增补中的过期表述（todo：lead 可在各节加删除线/注记，不必改历史）：stride2/ConvTranspose 已由 exactconv/CT2D 覆盖；dwconv raw/f16 不可行仍真；gather K≤64 仍真但有列分块规避；gather/scatter “未做”→ gather 已完成、scatter 仍无；图编译器 OPS 5+14 → 现 OPS 40+/TILE_OPS 21+ 等；5 节点图 1.406ms 为早期数；半残 `test_xmnpu_onnx_qconv` 4/4→10/10→19/19 是历史进展。
- 13:55 节（task-28：480/640 exact 真机 0 mismatch、runner `--split-nodes 3000 --no-inspect`、GC.pack_arena、960x544）引用文件均存在；480/640 `--verify` 未由本次 QA 重跑（kc-conv 13:55 报告为准）。

### 4.2 `sdk/xmnpu/` 残留与布局（→ lead 清理）

- 根目录 07:57 旧副本：`xmnpu_graph_compiler.py`（53576B，md5 与 `tools/` 不同）、`xmnpu_conv_ops.py`、`xmnpu_conv_graph_test.py`、`test_xmnpu_onnx_{conv,gather,groupconv,qconv,slice}.py`（与 `tools/` 新版重复且过期）。
- `sdk/xmnpu/artifacts/` 同时存在扁平布局（`fsr402_approx/...`）与嵌套误拷 `sdk/xmnpu/artifacts/xmnpu/{kernels,fsr402_*}`；另有 `sdk/xmnpu/artifacts/npu/prepost/...`（fsr-prepost 产物）。建议统一为扁平并删嵌套。
- 同步缺口（workspace vs `sdk/xmnpu`）：
  - tools 仅工作区有 `test_xmnpu_fp8_decode.py`；仅 SDK 有 `tools/xmnpu_kgraph_run.cpp`。（`aarch64.py`、`fastxref.py` 属通用工具，可忽略。）
  - notes 仅工作区有 `xmnpu-fp8-analysis.md`。
  - artifacts 仅工作区有 `fsr402_body_e2e`（sdk 只拷了 results.json）、`fsr402_e2e`、`fsr402_exacte2e`、`qa`。
- 另：`artifacts/xmnpu/fsr402_exacte2e/results.json` 在 sdk 存在但目录其它文件未同步；`sdk/xmnpu/artifacts/npu/prepost` 与工作区 `artifacts/npu/prepost` 对应。

### 4.3 `notes/xmnpu-toolchain-status.md`（工作区已做局部修复 + 追加 §15）

- 标题/§1 表/§2 命令/§4 遗留 停在 00:46 口径：§1 图编译器行“OPS 5 个 + TILE_OPS 14 个”、elem 行重复旧句、缺 phase/exactconv/fsr402 e2e/fp8/QA 行；§2 用 `python3` 且 `onnx_qconv` 重复两行；§4“gather/scatter 未做”与 §1 矛盾；§5 索引重复 `xmnpu-onnx-frontend.md`；§6 FSR4 结论为近似期数字；§10 标题重复；§14 止于 10:45。
- 已改：标题日期/口径注记；§2 命令改 `tools/mlvenv/bin/python`、合并重复 onnx_qconv、补 QA 驱动/设备抽测入口；追加 §15（本次 QA 汇总、测试快照、设备抽测表、未做项、文档待办）。旧 §1/§4/§6/§10 保留原样，建议 lead 整段重写时以 §15 为准。

## 5. 未做 / 建议

- 真机未重跑：`fsr402_full --verify --all`（480/640 exact）、`fsr402_scale --verify|--full-review`、`fsr402_fast --shapes 480x360,640x480,960x544`（13:34 结果见 `notes/xmnpu-fsr402-fast.md`）、`fsr402_body/ct2d --verify`、`fsr4_fp8 --device`。
- `test_xmnpu_graph_tile.py` 是 device-only，未纳入本地 QA 驱动（已纳入设备冒烟脚本）。
- `test_xmnpu_fp8_quant.py --device --no-full-chain` 仅验证 quant/dequant 内核；fp8 全链仍是分析/待接。
- 建议 lead 定稿 README：顶部加“当前状态（14:10）”摘要（或直接以 QA 状态块替换），目录表补新工具，清理 SDK 旧副本与嵌套 artifacts。
