# Round 85 文档 / SDK 同步记录（P1 rank-3 NCL 1D MaxPool/AveragePool Stage B：N≥1 主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r85`（工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r85`）
> 基线 / 主仓：`4e078fb`（Round84）· 集成：`qwen/pool1d-batch@9febfe2`（父 `c747667`；3 files +220/-78）cherry-pick 到 `4e078fb`，无冲突，提交 `cb8b5d2`；diff vs `4e078fb` 为 **3 files +220/-78** · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 集成来源：Qwen 分支 `qwen/pool1d-batch`（分支基线 `c747667`，单提交 `9febfe2`），**3 files +220/-78**：`tools/xmnpu_lowering.py` +12/-13、`tools/test_xmnpu_onnx_pool1d.py` +140/-18、`notes/xmnpu-p1-pool1d.md` +68/-47。
- cherry-pick 到 main `4e078fb`（保留 Round80–R84 全部内容，含 R82 Pool1d Stage A、R83 边界 IO rank-3 NCL Stage C 与 R84 rank-3 NCL GlobalAveragePool Stage A）：**无冲突自动合并**，生成提交 `cb8b5d2`（沿用上游提交信息/作者/日期）；diff vs `4e078fb` 为 **3 files +220/-78**（与本轮上游提交相同，无额外本地改动）。
- R84 GAP1d 保留（仅核对、未改）：`_init_state` rank-3 `ncl_lift` 消费者仍含 `Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool` 五者；`_lower_gap`（:4557）rank-3 dispatch、`_lower_gap_rank3`（:4583）、`_materialize_gap`（:1573）rank-3 分支与 `gap1d` 测试未动。
- 未改 `tools/xmnpu_ir.py`/`tools/xmnpu_onnx_importer.py`/registry（IR registry **87 不变**、`LOWERING_OPS` 48 不变）/guard/preflight/阈值/默认行为/ELF/kernel/runtime/plan ABI/QA/waiver。

## 2. Pool1d Stage B 语义与限制

- **范围**：ONNX rank-3 **NCL** `[N,C,L]` 的 `MaxPool`/`AveragePool` f16 主机 lowering 扩展到 **N≥1（batch）**（Stage B）；基线 Stage A 仅 N=1。M=1/2D（rank-4 NCHW/NHWC）池化路径逐字节不变。
- **实现（`tools/xmnpu_lowering.py`，+12/-13）**：
  1. `_pool_common_1d`（:4372）删除 `if N != 1: raise _err("E_LOWERING", ...)` 门禁；Stage A 的升维复用（`[N,C,1,L]`、`KH=1,KW=K`、pad `[0,p_begin,0,p_end]`、stride `[1,s]`）、1D 几何校验与 2D pool 发射路径全部不变。
  2. docstring 更新为 Stage B scope（N≥1），说明 **两条发射路径本就 batch-aware**：`xmnpu_kernels_pool` 展开按 batch 循环并逐 batch 计算 `src_off`/`dst_off`；gather+tile fallback 携带 `dims=[N, H*W, Cp]` 并逐 batch `copy2d`（既有 rank-4 N=2 pool 用例已证明），因此 N>1 **无需逐 batch 分解/重构**。
  3. 不支持算子 hint（:6343）更新：`rank-3 NCL N=1` → `rank-3 NCL N>=1`。
  4. 消费者扫描注册、`_pool_common` 分流、`_lower_pool` 输出注册、`_io_entry` 的 `ncl1d` 分支均为 Stage A 既有代码，本就按 `N` 参数化（`N*1*L*Cp*2` 物理字节、`logical_shape=(N,C,1,L)`），本轮未改。
- **N=1 行为逐字节不变**（仅删除 N!=1 门禁 + docstring/hint）；rank-4 2D pool 行为逐字节不变（`test_xmnpu_lowering.py` 311/311、`test_xmnpu_ir.py` 36/36）。无新 ELF/内核库/runtime/plan ABI。
- **语义/数值**：MaxPool pad 填 `-inf`；AveragePool pad 对和贡献 0，`count_include_pad=1` 除数恒 K，`cip=0` 除数为有效槽数（全 pad 窗口拒绝）；逐 batch 独立无串扰。f16 计算，对比独立显式循环 numpy fp32 参考（`_ref_maxpool1d`/`_ref_avgpool1d`），容差 `atol=rtol=2e-2`（链式 3e-2）。
- **测试**：`tools/test_xmnpu_onnx_pool1d.py` 92→**144/144 PASS**（Stage A 92 − 1 个 N=2 负例 + 53 个 batch 断言；最大误差 **0.000977**，多 band OL=260 N=2）。新增覆盖：batch MaxPool/AveragePool N=2/3/4、非对称 pads、`count_include_pad`、`auto_pad`、f16 图输入、Cp padding、多 band（banded fallback）、链式 Conv1d→MaxPool N=2/3 与 MaxPool→MaxPool N=2。
- **限制（保持 fail-closed，结构化 `E_LOWERING`/`E_SHAPE_INFER`/图输入门禁，不崩溃/不静默误算）**：rank-5 3D pool、`dilation > 1`、`ceil_mode = 1`、非 f16/f32 dtype（f64/i8/u8/i32/i64 等）、动态 shape、量化池化、`storage_order != 0`、空窗口、AveragePool 全 pad 且 `cip=0`、rank-3 NLC 输入等均拒绝；本次仅解除 batch N≥1 限制。
- **与 main 既有能力的衔接（口径更正）**：上游 `notes/xmnpu-p1-pool1d.md` 保留分支基线 `c747667` 的历史表述（"不含 Stage C `pack_input`，另一分支负责"、"`test_xmnpu_onnx_gap1d.py` 基线不含 Gap1d，跳过"）。在合入后的 main（`4e078fb`+R85）：**Stage C `pack_input`/`unpack_output` rank-3 NCL 已在 main**（R83 集成，`test_xmnpu_io_ncl1d.py` **52/52** 通过）；**Gap1d Stage A 已在 main**（R84 集成，`test_xmnpu_onnx_gap1d.py` **111/111** 通过）；本轮回归均在 main 集成态实测通过（pool1d 测试本身仍用 Stage A 方式手动 staging，不依赖 Stage C；`io_ncl1d` 52/52 验证 Stage C 仍在）。

## 3. 主机回归（全部 RC=0，54 条目 + QA 26/26）

- 环境：TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r85`（日志 `logs/*.log`、总表 `results.txt`、脚本 `run_all.sh`）；fixtures 仅临时只读 symlink：`models/onnx`、`models/prepared`、`models/golden/*.npz`、`tools/fsr4/tests`（均指主仓，跑后全部删除）；`artifacts`、`tools/mlvenv`、`tools/npu/out` 为环境已链接。
- `py_compile` PASS（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_pool1d.py`、`tools/test_xmnpu_onnx_gap1d.py`）。
- 目标/新增：**pool1d 144/144**（max_abs 0.000977）；**gap1d 111/111**（max_abs 0.000464，R84 仍在）；**io_ncl1d 52/52**（R83 Stage C 仍在）；IR **36/36**（registry 87）；lowering **311/311**；p1_lowering_extra **65/65**。
- Conv/几何：conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35。
- 前端/算子：range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13。
- 守卫/基础：guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS（ulp_accum、ulp_mobilenet）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190（TOTAL 190 checks: PASS）；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（FAILS []，35.5s）。**夹具环境记录（如实）**：首次运行 QA 时未建 `tools/fsr4/tests` 只读 symlink，17/26 通过、9 项失败（`exactconv`、`fsr402_body`、`fsr402_ct2d`、`fsr402_exact_ct2d`、`fsr402_exact_e2e`、`fsr402_fast`、`fsr402_p0`、`fsr402_full`、`fsr402_p36`），均因缺少 `.../tools/fsr4/tests/fsr4_ref_64x40_seed0.npz`（`FileNotFoundError`）；补齐只读 symlink 到主仓 `tools/fsr4/tests` 后重跑 **26/26 PASS**。54 条目回归运行期间已具备 `models/*` 夹具 symlink，全部 RC=0。

## 4. 计数（main ff 后实测）

- root：tools **287 py**（未新增工具）；notes **368 md / 371 files**（+1 md：本同步记录）。
- sdk/xmnpu：tools **287 py**；notes **368 md / 371 files**；`git ls-files sdk/xmnpu` **801 files / 20,228,510 B**；`find sdk/xmnpu -type f` **1,533 files / 298,641,873 B**（含未入库 `artifacts` 等）；`du -sb sdk/xmnpu` **298,705,963 B**（= find+64,090；main ff 后实测）。
- 基线（main `4e078fb`，Round84）：root tools 287 py；notes 367 md/370 files；sdk tracked 800 files/20,192,380 B；find 1,532 files/298,605,743 B；du 298,669,767 B。
- SDK 增量：tracked +1 新文件（`notes/xmnpu-p3-sdk-sync-20261226-r85.md`）；既有镜像同步 5 个文件（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_pool1d.py`、`notes/xmnpu-p1-pool1d.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`）、SDK `README.md`/`CHANGELOG.md`、root `README.md` 新增 Round85 节。
- 同步范围（root 与 `sdk/xmnpu/` 同相对路径）：`tools/{xmnpu_lowering.py,test_xmnpu_onnx_pool1d.py}`（镜像）、`notes/{xmnpu-p1-pool1d.md,xmnpu-toolchain-status.md（新增 §139）,xmnpu-v1-acceptance.md（新增 Round85 条目）,xmnpu-p3-sdk-sync-20261226-r85.md（新建）}`、SDK `README.md`/`CHANGELOG.md` 新增 Round85 节、root `README.md` 新增 Round85 节。
- 口径说明：main 的 `find`/`du` 含 `sdk/xmnpu/artifacts` 等未入库/被忽略目录；worktree 无该未入库内容。

## 5. 限制与未做

- **仅主机/离线**：未触设备/adb/su/NPU，未真机，未 push；不得写 device proven。
- 仅 rank-3 NCL `MaxPool`/`AveragePool` f16 主机 lowering 的 N≥1（Stage B）；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。
- 其他限制（rank-5、dilation>1、ceil_mode=1、非 f16、动态 shape、量化等）保持 fail-closed；rank-4 2D pool 与 N=1 行为逐字节不变；`notes/xmnpu-p1-pool1d.md` 为上游历史记录原样引入（main 现状见 §2）。
- 未改其他 worktree/分支；未改 R72–R84 计数校准历史与 AGENTS §5；夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean。
