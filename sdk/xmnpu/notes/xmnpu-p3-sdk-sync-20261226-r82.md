# Round 82 文档 / SDK 同步记录（P1 rank-3 NCL 1D MaxPool/AveragePool Stage A 主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r82`（工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r82`）
> 基线 / 主仓：`54e2adc`（Round81）· 集成：`54e2adc` 之上 cherry-pick `qwen/pool1d-stage-a` 单提交 `0f994d9`（父 `b5fc081`；3 files +769/-9；见 git log） · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 集成来源：Qwen 分支 `qwen/pool1d-stage-a`（父 `b5fc081`，单提交 `0f994d9`），**3 files +769/-9**：`notes/xmnpu-p1-pool1d.md` +128（新建）、`tools/test_xmnpu_onnx_pool1d.py` +521（新建）、`tools/xmnpu_lowering.py` +120/-9。
- cherry-pick 到 main `54e2adc` 后 diff vs main 仍为 **3 files +769/-9**；`tools/xmnpu_lowering.py` 自动合并，**无冲突**（未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry）。提交 `2ebdea5`。
- 保留 Round80 rank-3 MatMul batch=1 广播与 Round81 Range/OneHot 全部能力；IR registry 87 不变（`len(IR.IR_OPS) == 87`、`IR_OPS`/`OP_CATEGORY` 均 87；`LOWERING_OPS` 48 不变）。
- 集成后回归验证 Round80/Round81 能力全部保留并通过：matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、range 19/19、onehot 21/21、cumsum 24/24、conv1d/conv1d_batch/ct1d/ct1d_batch 等系列全绿。

## 2. 1D Pool Stage A 语义与限制（准确口径）

- **范围**：ONNX **rank-3 NCL `[N, C, L]` 的 `MaxPool`/`AveragePool`（1D，Stage A）** f16 `N=1` 主机 lowering（`MaxPool`/`AveragePool` 复用既有 2D 路径，无新增 1D kernel）。
- **实现**：`tools/xmnpu_lowering.py` 新增 `_pool_common_1d`（:4361），将 rank-3 NCL `[N,C,L]` 池化**升维**为等价 2D 几何 `[N,C,1,L]`：`KH=1, KW=K`、pad `[0,p_begin,0,p_end]`、stride `[1,s]`，复用既有 2D pool 路径与 kernel 选择（`_lower_pool` :4497；`out_rank == 3` 时登记逻辑 NCL、物理 `[N,1,OL,Cp]`，:4535-4541）。图输入/输出注册沿用 Conv1d Stage A 的 NCL/NHWC 契约（物理 `[N,1,L,Cp]`，`ncl1d`/`ncl_logical_shape` 标记）。
- **支持组合**：`MaxPool`/`AveragePool` × kernel{1,2,3} × stride{1,2} × pads{0, 非对称} × `count_include_pad`{0,1} × `auto_pad`（importer 归一 `SAME_UPPER`/`SAME_LOWER`/`VALID` 为 pads）；f16 计算。
- **数值/测试**：独立显式循环 numpy fp32 参考对拍（f16 输出），容差 `2e-2`（链式 `3e-2`）；实测 **max_abs 0.000935**（多 band `OL=260`）。新增 `tools/test_xmnpu_onnx_pool1d.py` **92/92**（形状/数值/IO 布局/链式 conv-pool、pool-pool/各负例）。
- **fail-closed 限制**（显式 `E_LOWERING`/`E_SHAPE_INFER`，不崩溃/不静默误算）：`N>1`、`rank-5`、`dilation>1`、`ceil_mode=1`、非 f16/f32 dtype（如 f64/i8）、`storage_order!=0`、`auto_pad!=NOTSET`（直连 IR 时）、空窗口、输出 shape 不符、`AveragePool cip=0` 全 pad 窗口。**未支持**：动态 shape、量化、rank-5、`N>1`、`dilation>1`、`ceil_mode=1`、非 f16 计算。
- **rank-4 行为不变**：既有 2D pool 路径逐字节不变（仅新增 out_rank==3 分支与 `_pool_common_1d`）。
- **既有缺口（本轮未改）**：`pack_input` 的 rank-3 NCL 属 Conv1d Stage C 既有缺口，本轮未改（测试以手动 staging 绕过，非新引入）。
- 无新增/修改 ELF、kernel、runtime、plan ABI、guard、preflight、waiver、阈值、默认行为；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry。

## 3. 主机回归（全部 RC=0，51 条目 + QA 26/26）

- 环境：TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r82`（日志 `logs/*.log`、总表 `results.txt`、脚本 `run_all.sh`）；fixtures 仅临时只读 symlink（`models/onnx`、`models/prepared`、`models/golden/*.npz` 27 个、`tools/fsr4/tests`），跑后全部删除；`artifacts`、`tools/mlvenv`、`tools/npu/out` 为环境已链接。
- py_compile PASS（`xmnpu_lowering.py`、`test_xmnpu_onnx_pool1d.py`）。
- 目标/新增：**pool1d 92/92**；IR **36/36**（registry 87）；lowering **311/311**；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24。
- MatMul/Gemm：matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24。
- Conv/基础：convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13。
- 守卫/基础：guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS（ulp_accum、ulp_mobilenet）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190（TOTAL 190 checks: PASS）；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（FAILS []，35.6s）。

## 4. 计数（main ff 后实测）

- root：tools **285 py**（`find tools -maxdepth 1 -name '*.py'`，+1：`test_xmnpu_onnx_pool1d.py`）；notes **363 md / 366 files**（+2：`xmnpu-p1-pool1d.md`、本同步记录）。
- sdk/xmnpu：tools **285 py**；notes **363 md / 366 files**；`git ls-files sdk/xmnpu` **794 files / 20,081,663 B**；`find sdk/xmnpu -type f` **1,526 files / 298,495,026 B**（含未入库 `artifacts` 等）；`du -sb sdk/xmnpu` **298,558,752 B**（main ff 后实测）。
- 基线（main `54e2adc`，Round81）：tools 284 py；notes 361 md/364 files；sdk tracked 791 files/20,021,519 B；find 1,523 files/298,434,882 B；du 298,498,456 B。
- SDK 增量：tracked +3 新文件（`tools/test_xmnpu_onnx_pool1d.py`、`notes/xmnpu-p1-pool1d.md`、`notes/xmnpu-p3-sdk-sync-20261226-r82.md`），既有镜像同步 6 个文件（`tools/xmnpu_lowering.py`、`notes/{xmnpu-toolchain-status.md,xmnpu-v1-acceptance.md}`、SDK `README.md`、SDK `CHANGELOG.md`）。
- 同步范围（root 与 `sdk/xmnpu/` 同相对路径）：`tools/{xmnpu_lowering.py（镜像）,test_xmnpu_onnx_pool1d.py（新建）}`、`notes/{xmnpu-p1-pool1d.md（新建）,xmnpu-toolchain-status.md（新增 §136）,xmnpu-v1-acceptance.md（新增 Round82 条目）,xmnpu-p3-sdk-sync-20261226-r82.md（新建）}`、SDK `README.md`/`CHANGELOG.md` 新增 Round82 节、root `README.md` 新增 Round82 节。
- 口径说明：main 的 `find`/`du` 含 `sdk/xmnpu/artifacts` 等未入库/被忽略目录；worktree 无该未入库内容。

## 5. 限制与未做

- **仅主机/离线**：未触设备/adb/su/NPU，未真机，未 push；不得写 device proven。
- 1D Pool 仅 Stage A（rank-3 NCL、f16、N=1、kernel{1,2,3}×stride{1,2}×pads/cip/auto_pad 升维复用 2D）；`N>1`/rank-5/`dilation>1`/`ceil_mode=1`/非 f16/动态 shape/量化 fail-closed。
- rank-4 2D pool 行为不变；`pack_input` rank-3 NCL Stage C 缺口属既有缺口，本轮未改。
- 无新 ELF/kernel/runtime/plan ABI/guard；未改其他 worktree/分支；未改计数校准历史与 AGENTS §5；夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean。
