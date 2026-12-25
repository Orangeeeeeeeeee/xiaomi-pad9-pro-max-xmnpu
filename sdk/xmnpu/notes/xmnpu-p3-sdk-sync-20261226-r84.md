# Round 84 文档 / SDK 同步记录（P1 rank-3 NCL GlobalAveragePool（1-D）f16 主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r84`（工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r84`）
> 基线 / 主仓：`00f008a`（Round83）· 集成：`qwen/gap1d` 单提交 `dd47a94`（父 `54e2adc`；3 files +598/-5；原 lowering +68/-5），cherry-pick 到 `00f008a` 并语义解冲突，提交 `3baad78`；diff vs `00f008a` 为 **3 files +596/-2**（lowering +66/-2） · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 集成来源：Qwen 分支 `qwen/gap1d`（父 `54e2adc`，单提交 `dd47a94`），**3 files +598/-5**：`tools/xmnpu_lowering.py` +68/-5、`tools/test_xmnpu_onnx_gap1d.py` +446（新建）、`notes/xmnpu-p1-gap1d.md` +84（新建）。
- cherry-pick 到 main `00f008a`（保留 R82 rank-3 NCL 1D MaxPool/AveragePool Stage A、R83 边界 IO rank-3 NCL `pack_input`/`unpack_output` Stage C）：**唯一冲突 hunk** 在 `tools/xmnpu_lowering.py` `_init_state` 的 rank-3 `ncl_lift` 消费者与注释处（HEAD 为 R82 的 `("Conv","ConvTranspose","MaxPool","AveragePool")`，`dd47a94` 为 `("Conv","ConvTranspose","GlobalAveragePool")`）；按语义并集解决为 `("Conv","ConvTranspose","MaxPool","AveragePool","GlobalAveragePool")`，注释合并为 Conv1d / 1-D pool / 1-D GAP，其余四个 hunk 自动合并。因此 diff vs `00f008a` 为 **3 files +596/-2**（相对原提交 -2 行来自合并后的 op 列表与注释折行），提交 `3baad78`。
- 保留 Round80 MatMul batch=1 广播、Round81 Range/OneHot、Round82 rank-3 NCL 1D Pool Stage A 与 Round83 边界 IO rank-3 NCL 全部能力；IR registry **87 不变**（`LOWERING_OPS` 48 不变）；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/guard/preflight/阈值/默认行为/ELF/kernel/runtime/plan ABI/QA/waiver。

## 2. rank-3 NCL GlobalAveragePool（1-D）语义与限制

- **范围**：ONNX `GlobalAveragePool` rank-3 **NCL** `[N,C,L]`（1-D 全局均值池化）→ 输出 `[N,C,1]` 的 f16 主机 lowering（Stage A）；`N>=1` 均支持（N>1 经现有 N-aware GAP kernel/fallback 逐 batch 验证）；`C` 对齐或 padding（`Cp=_align16(C)>=C`）；`L>=1`；静态 shape；f16。
- **复用路径**：现有 GAP kernel/fallback（`gap_f16`，f32 累加；`L>1024` 走 gather+tile_add fallback，f16 累加，为既有 GAP 行为）；无新 ELF/kernel/runtime/plan ABI。
- **实现（`tools/xmnpu_lowering.py`，4 处 hunk）**：
  1. `_init_state` rank-3 `ncl_lift`（:471-478）：被 `Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool` 消费的 rank-3 float 输入按 NCL 登记 lifted ready（`rank=4, N, H=1, W=L, C, Cp, logical_shape=(N,C,1,L), ncl1d=True, ncl_logical_shape=(N,C,L)`；物理 bytes `N*1*L*Cp*2`，NHWC `[N,1,L,Cp]`）。
  2. `_lower_gap`（:4558）头部 rank-3 dispatch（:4561-4563）；rank-4 体未改。
  3. 新增 `_lower_gap_rank3`（:4584-4633）：校验 `len(xin_shape)==3`、`ncl1d`、`ncl_logical_shape==graph shape`、lifted 物理形状（rank-4 `[N,C,1,L]`）、`out_shape==[N,C,1]`，全部结构化 fail-closed；写 GAP view（`H=1, W=L, out_rank=3`）复用现有 GAP emit。
  4. `_materialize_gap`（:1573）新增 `elif len(out_shape)==3`（:1586）：ready `rank=3, H=1, W=1, L=1, ncl1d=True, ncl_logical_shape=out_shape`，物理 NHWC `[N,1,1,Cp]`；rank-2/4 分支不变。
- **io_entry 契约**：输入 rank-3 NCL `[N,C,L]`（`logical_layout=NCL`）/物理 NHWC `[N,1,L,Cp]`；输出 `[N,C,1]`/物理 `[N,1,1,Cp]`；`channel_pad=Cp, channel_logical=C, dtype=f16`；padding 通道读回 0。R83 的 `pack_input`/`unpack_output` 对 rank-3 NCL 的 `<->` 映射可直接覆盖该输出条目（`[N,C,1] <-> [N,1,1,Cp]`）。
- **rank-4 GAP**：`_lower_gap` rank-4 路径逐字节不变（仅在函数头部新增 rank-3 dispatch；`_materialize_gap` 新增 rank-3 分支）；`test_xmnpu_lowering.py` 311/311 通过。
- **限制（fail-closed，结构化诊断不静默）**：rank-5 输入注册处 `E_LOWERING "graph input 'x' has unsupported rank 5"`；NLC rank-3 输入（`fold_constants=False` 常量按 NLC 物化无 `ncl1d`）→ `E_LOWERING "...NLC rank-3 input is not supported"`（hint 提示重写为 NCL；经 ONNX importer 的 rank-3 常量喂 GAP 按 NCL 解释并正确 lowering，该门禁是防御性）；错误输出 shape `[N,C,2]`/通道 `[N,7,1]` → importer `E_SHAPE_INFER "shape inference produced ..."`；非 f16：`lower_graph(precision="f64")` → `E_LOWERING "unsupported lowering precision 'f64'"`、DOUBLE 图输入 → `E_LOWERING "unsupported dtype 'f64'"`、`compile_model(precision="f32")` → `E_DTYPE "P1 lowering computes in f16 only"`、`precision="f64"` → `E_DTYPE "unsupported --precision"`；动态 shape、量化不在 Stage A 范围。
- **备注**：`tools/xmnpu_dense.py:130 dense_f32_f16` 的 `RuntimeWarning: overflow encountered in cast` 为**既有**现象（rank-4 GAP 同样出现），逻辑区输出正确，无害。
- **测试证据**：新增 `tools/test_xmnpu_onnx_gap1d.py` **111/111 PASS**，`max_abs_error=0.000464`（atol=2e-2）；独立 numpy fp32 三重循环 L 轴均值参考，经 lowering + GC `interpret` 对拍（f16）；手动 staging（NCL logical ↔ NHWC `[N,1,L,Cp]` physical，legacy interpret env 字节，不依赖 io-ncl1d）。正例 10 组：直接 NCL（N=1 C=5 L=13、C=16 L=4、C=8 L=1、C=3 L=260、N=2 C=5 L=13、N=2 C=7 L=26）、Conv1d→GAP 链式（N=1、N=2）、fallback `L=1100`（>1024，gather+tile_add，N=1、N=2；检查 note `"gather+tile_add fallback"`）；负例 8 组（rank5、nlc_const、wrong_out_shape、wrong_out_channels、f64_precision、f64_input、f32_compile、f64_compile）；均检查 io_entry 字段、物理字节布局 `[N,1,1,Cp]` 与 padding 通道为 0。

## 3. 主机回归（全部 RC=0，54 条目 + QA 26/26）

- 环境：TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r84`（日志 `logs/*.log`、总表 `results.txt`、脚本 `run_all.sh`）；fixtures 仅临时只读 symlink（`models/onnx`、`models/prepared`、`models/golden/*.npz`、`tools/fsr4/tests`），跑后全部删除；`artifacts`、`tools/mlvenv`、`tools/npu/out` 为环境已链接。
- py_compile PASS（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_gap1d.py`）。
- 目标/新增：**gap1d 111/111**（max_abs 0.000464）；**pool1d 92/92**（R82 Stage A 仍在）；**io_ncl1d 52/52**（R83 Stage C 仍在）；IR **36/36**（registry 87）；lowering **311/311**；p1_lowering_extra **65/65**。
- Conv/几何：conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35。
- 前端/算子：range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13。
- 守卫/基础：guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS（ulp_accum、ulp_mobilenet）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190（TOTAL 190 checks: PASS）；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（FAILS []，35.4s）。

## 4. 计数（main ff 后实测）

- root：tools **287 py**（`find tools -maxdepth 1 -name '*.py'`，+1：`test_xmnpu_onnx_gap1d.py`）；notes **367 md / 370 files**（+2：`xmnpu-p1-gap1d.md`、本同步记录）。
- sdk/xmnpu：tools **287 py**；notes **367 md / 370 files**；`git ls-files sdk/xmnpu` **801 files / 20,169,999 B**；`find sdk/xmnpu -type f` **1,533 files / 298,583,363 B**（含未入库 `artifacts` 等）；`du -sb sdk/xmnpu` **298,647,239 B**（main ff 后实测）。
- 基线（main `00f008a`，Round83）：tools 286 py；notes 365 md/368 files；sdk tracked 797 files/20,133,307 B；find 1,529 files/298,546,670 B；du 298,610,546 B。
- SDK 增量：tracked +4 新文件（`tools/test_xmnpu_onnx_gap1d.py`、`notes/xmnpu-p1-gap1d.md`、`notes/xmnpu-p3-sdk-sync-20261226-r84.md` 等；实际：+4 = test/上游笔记/本同步记录；镜像同步 `tools/xmnpu_lowering.py`、`notes/{xmnpu-toolchain-status.md,xmnpu-v1-acceptance.md}`、SDK `README.md`/`CHANGELOG.md`），见下节同步范围。
- 同步范围（root 与 `sdk/xmnpu/` 同相对路径）：`tools/{xmnpu_lowering.py（镜像）,test_xmnpu_onnx_gap1d.py（新建）}`、`notes/{xmnpu-p1-gap1d.md（新建）,xmnpu-toolchain-status.md（新增 §138）,xmnpu-v1-acceptance.md（新增 Round84 条目）,xmnpu-p3-sdk-sync-20261226-r84.md（新建）}`、SDK `README.md`/`CHANGELOG.md` 新增 Round84 节、root `README.md` 新增 Round84 节。
- 口径说明：main 的 `find`/`du` 含 `sdk/xmnpu/artifacts` 等未入库/被忽略目录；worktree 无该未入库内容。

## 5. 限制与未做

- **仅主机/离线**：未触设备/adb/su/NPU，未真机，未 push；不得写 device proven。
- 仅 rank-3 NCL `GlobalAveragePool` f16 主机 lowering；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。
- rank-4 GAP 行为逐字节不变；NLC/rank-5/wrong shape/f64 compile 等 fail-closed 限制见 §2。
- 未改其他 worktree/分支；未改 R72–R83 计数校准历史与 AGENTS §5；夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean。
