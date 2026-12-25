# Round 83 文档 / SDK 同步记录（P1 边界 IO：rank-3 NCL `pack_input`/`unpack_output` 修复集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r83`（工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r83`）
> 基线 / 主仓：`c747667`（Round82）· 集成：`c747667` 之上 cherry-pick `qwen/io-ncl1d` 单提交 `1c0c907`（父 `54e2adc`；3 files +584/-7；见 git log） · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 集成来源：Qwen 分支 `qwen/io-ncl1d`（父 `54e2adc`，单提交 `1c0c907`），**3 files +584/-7**：`tools/xmnpu_lowering.py` +56/-7、`tools/test_xmnpu_io_ncl1d.py` +427（新建）、`notes/xmnpu-p1-io-ncl1d.md` +101（新建）。
- cherry-pick 到 main `c747667` 后 diff vs main 仍为 **3 files +584/-7**；`tools/xmnpu_lowering.py` 自动合并**无冲突**（Round82 Pool1d Stage A 位于 :4306-4540，边界 IO 位于 :6581+，不同区域），提交 `53dbc5b`。Round82 Pool1d 行为保持不变。
- 保留 Round80 MatMul batch=1 广播、Round81 Range/OneHot、Round82 rank-3 NCL 1D Pool Stage A 全部能力；IR registry **87 不变**（`LOWERING_OPS` 48 不变）；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/guard/preflight/阈值/默认行为/ELF/kernel/runtime/plan ABI/QA/waiver。

## 2. 边界 IO rank-3 NCL 修复语义与限制（准确口径 Stage C）

- **范围**：仅 `tools/xmnpu_lowering.py` 主机侧边界辅助函数 `pack_input`/`unpack_output` 对 rank-3 `io_entry` 且 `logical_layout == "NCL"` 的路径；针对 Conv1d/ConvTranspose1d（及 Round82 Pool1d）图 IO 的既有 Stage C 缺口。
- **pack_input**：逻辑 `[N,C,L]` f32/f16 → 物理 NHWC `[N,1,L,Cp]` f16 字节（`np.transpose(a,(0,2,1))` 写入 `phys[:,0,:,:C]`，`Cp-C` 补零列保持 0 bytes），返回 uint8 1D 字节数组，长度 `N*1*L*Cp*2`。
- **unpack_output**：物理 `[N,1,L,Cp]` 字节 → 取 `phys[:,0,:,:C]`，`transpose(0,2,1)` 回 `[N,C,L]`，`np.ascontiguousarray` 后 f32。
- **兼容不变**：仅当 `logical_layout == "NCL"` 精确判定才走新分支；rank-3 NLC（`"linear"` 或缺失 `logical_layout`）、rank-4 NCHW/NHWC、rank-2 NC、int 路径逐字节不变。
- **校验**：新增 `_ncl_rank3(io_entry, lshape)`：`channel_pad < C` 或 `physical_shape != [N,1,L,Cp]` 误标 → 清晰 `ValueError`；`logical_shape`/`channel_pad` 缺失由 KeyError 改为清晰 `ValueError`（仅错误消息类型，正常 entry 不变）。
- **限制/口径**：
  - 仅主机/离线；未触设备/NPU，未做设备验证，**不得写 device proven**。
  - 仅主机侧边界辅助函数；未改 lowering 算法、张量布局策略、设备路径。
  - 设备侧 rank-4 专用 `_unpack_output` 辅助未动；**当前无 NCL 设备路径**——未来 Conv1d/Pool1d 真机若需 NCL 设备路径另行处理。
  - 无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动。
- **测试证据**：新增 `tools/test_xmnpu_io_ncl1d.py` **52/52**（真实 Conv1d lowerer io_entry、N=1/N=2、C 对齐 C=16 与不对齐 C=5、L∈{1,4,13}、种子随机/非对称/极端值/NaN/inf 位模式、f16 输入、L=0/C=0 退化、手工 Pool1d 等价 entry、rank-3 NLC/rank4/rank2 回归、负例 ValueError）。staged 路径经 legacy interpret 对拍：`pack_input` 写入 init hex → `compile_graph/interpret` → `unpack_output`，与手动 staging 逐位一致，对 numpy fp32 Conv1d 参考 **max_abs≈1.8e-3**（实测 0.001798）。
- **Round82 真实 Pool1d lowerer `io_entry` 快速验证（只读 demo，不新增/改行为）**：MaxPool1d `[1,5,13]`（K=2,S=1）lower 得输入 `logical [1,5,13] NCL → physical [1,1,13,16]`、输出 `logical [1,5,12] NCL → physical [1,1,12,16]`（Cp=16）；`pack_input` 与独立 numpy transpose+zero-pad 参考逐位一致、padding 区全 0、输入/输出 `unpack_output` 往返逐位精确。结果：**POOL1D_IO_CONTRACT_OK**（仅主机/离线只读 demo；脚本 `verify_pool1d_io.py` 在 TMPDIR，未入库）。

## 3. 主机回归（全部 RC=0，50 条目 + QA 26/26）

- 环境：TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r83`（日志 `logs/*.log`、总表 `results.txt`、脚本 `run_all.sh`）；fixtures 仅临时只读 symlink（`models/onnx`、`models/prepared`、`models/golden/*.npz`、`tools/fsr4/tests`），跑后全部删除；`artifacts`、`tools/mlvenv`、`tools/npu/out` 为环境已链接。
- py_compile PASS（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_io_ncl1d.py`）。
- 目标/新增：**io_ncl1d 52/52**；**pool1d 92/92**（验证 Round82 Stage A 仍在）；IR **36/36**（registry 87）；lowering **311/311**；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24。
- MatMul/Gemm：matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24。
- Conv/基础：convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13。
- 守卫/基础：guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS（ulp_accum、ulp_mobilenet）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190（TOTAL 190 checks: PASS）；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（FAILS []，36.6s）。

## 4. 计数（main ff 后实测）

- root：tools **286 py**（`find tools -maxdepth 1 -name '*.py'`，+1：`test_xmnpu_io_ncl1d.py`）；notes **365 md / 368 files**（+2：`xmnpu-p1-io-ncl1d.md`、本同步记录）。
- sdk/xmnpu：tools **286 py**；notes **365 md / 368 files**；`git ls-files sdk/xmnpu` **797 files / 20,133,307 B**；`find sdk/xmnpu -type f` **1,529 files / 298,546,670 B**（含未入库 `artifacts` 等）；`du -sb sdk/xmnpu` **298,610,546 B**（main ff 后实测）。
- 基线（main `c747667`，Round82）：tools 285 py；notes 363 md/366 files；sdk tracked 794 files/20,081,663 B；find 1,526 files/298,495,026 B；du 298,558,752 B。
- SDK 增量：tracked +3 新文件（`tools/test_xmnpu_io_ncl1d.py`、`notes/xmnpu-p1-io-ncl1d.md`、`notes/xmnpu-p3-sdk-sync-20261226-r83.md`），既有镜像同步 6 个文件（`tools/xmnpu_lowering.py`、`notes/{xmnpu-toolchain-status.md,xmnpu-v1-acceptance.md}`、SDK `README.md`、SDK `CHANGELOG.md`）。
- 同步范围（root 与 `sdk/xmnpu/` 同相对路径）：`tools/{xmnpu_lowering.py（镜像）,test_xmnpu_io_ncl1d.py（新建）}`、`notes/{xmnpu-p1-io-ncl1d.md（新建）,xmnpu-toolchain-status.md（新增 §137）,xmnpu-v1-acceptance.md（新增 Round83 条目）,xmnpu-p3-sdk-sync-20261226-r83.md（新建）}`、SDK `README.md`/`CHANGELOG.md` 新增 Round83 节、root `README.md` 新增 Round83 节。
- 口径说明：main 的 `find`/`du` 含 `sdk/xmnpu/artifacts` 等未入库/被忽略目录；worktree 无该未入库内容。

## 5. 限制与未做

- **仅主机/离线**：未触设备/adb/su/NPU，未真机，未 push；不得写 device proven。
- 仅主机侧 `pack_input`/`unpack_output` 的 rank-3 NCL 路径修复；不改 lowering 算法/布局策略/设备路径/guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver。
- 设备侧 rank-4 专用 `_unpack_output` 辅助未动；**当前无 NCL 设备路径**，未来 Conv1d/Pool1d 真机若需 NCL 设备路径另处理。
- 无新 ELF/kernel/runtime/plan ABI/guard；未改其他 worktree/分支；未改计数校准历史与 AGENTS §5；夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean。
