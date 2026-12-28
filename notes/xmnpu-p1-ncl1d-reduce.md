# P1 Reduce rank-3 NCL 长度轴支持（task Q11 + Q12）：ReduceMean/Sum/Max/Min/Prod `[N,C,L]` axis=2/-1，keepdims 0/1（2026-12-28）

状态：**本地 460/460 PASS**（`tools/test_xmnpu_onnx_reduce_ncl1d.py`，Q11 Mean/Sum/Max/Min）+ **171/171 PASS**（`tools/test_xmnpu_onnx_reduceprod_ncl1d.py`，Q12 ReduceProd）。主机/离线，f16 计算 vs 独立显式循环 numpy 参考。Q11 全用例最大误差 **0.00446606**（`conv_add` 链：Conv1d→Reduce→Add）；Q12 ReduceProd 全用例最大误差 **0.0256348**（`bn_rand_prod_n2_c5_l33_kd1`，f16 舍入，非 bug）。
**仅主机/离线**；未触设备/adb/su/NPU；不改 guard/preflight/阈值/ELF/内核库/SDK/主仓/其他 worktree；不 push。
基线：worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_reduceprod_ncl1d`，分支 `qwen/reduceprod-ncl1d`，父提交 `8a6af50`（Q11 rank-3 NCL 长度轴 Reduce Mean/Sum/Max/Min）。
rank-3 NCL 1D 基线见 `notes/xmnpu-p1-ncl1d-pool-ext.md`（池化）、`notes/xmnpu-p1-io-ncl1d.md`（IO）；rank-3 NLC reduce 基线见 `notes/xmnpu-p1-reduce-nlc.md`；rank-4 2D reduce 基线见 `notes/xmnpu-p1-reduce.md`。**本提交不改 rank-4 NCHW / rank-3 NLC / rank-2 NC 既有 Reduce 语义，也不改 GlobalAveragePool/GlobalMaxPool**（逐字节回归，见 §6）。

## 1. 结论

在现有 P1 `ReduceMean/ReduceSum/ReduceMax/ReduceMin` lowering 上补齐 **rank-3 NCL**（ncl1d lifted `[N,C,L]`）输入的
**长度轴（logical axis 2 / -1）** 归约，`keepdims=0/1`：

- 输入逻辑 `[N,C,L]`，物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`），f16、静态、N≥1、C≥1、L≥1；
- 单轴 `axes=[2]` 或 `[-1]`（二者等价）；
- `keepdims=1` → 逻辑 `[N,C,1]`（NCL，ncl1d 标记，物理 `[N,1,1,Cp]`，`ncl_logical_shape=(N,C,1)`）；
- `keepdims=0` → 逻辑 `[N,C]`（rank-2 NC，物理 `[N,Cp]`；**padding 通道 C..Cp-1 不泄入结果/IO**，unpack 只读 `:C`）；
- 复用现有 `xmnpu_ops.reduce` 内核（`reduce_f16`）：`outer=N`、`D=L`、`inner=Cp`，与 rank-3 NCL GlobalMaxPool 同一原语/语义；
- **Mean/Sum/Max/Min（Q11）与 ReduceProd（Q12）全部完成**（无 fail-closed 降级）。ReduceProd 在 NCL 长度轴安全：`reduce_f16` 按列独立归约，padding 列只产生不暴露的 padding 输出列（乘积为零），有效通道 :C 只读有效输入列、不受 padding 影响。

## 2. 语义与物理布局

- ONNX Reduce 系列对 rank-3 NCL 输入 `(N,C,L)`、`axes=[2]`（或 `[-1]`）的语义是按每个 `(n,c)` 对 L 个元素归约；`keepdims=1` 保留为 `(N,C,1)`，`keepdims=0` 为 `(N,C)`。
- NCL 输入来自 1-D 生产者（Conv1d/BN1d）lift 出的 **ncl1d rank-4 物理缓冲 `[N,1,L,Cp]`**（`H=1`、`W=L`、`Cp=align16(C)`）。`xmnpu_ops.reduce(outer=N, D=L, inner=Cp)` 把每个 batch 组的 L 行按 Cp 列归约，产出 `[N,Cp]`，其中列 `c` 是逻辑通道 `c` 在 L 上的归约；列 `C..Cp-1` 归约的是零 padding（sum/mean→0，max/min→0，**prod→0^L=0**），**无害且不被 IO 暴露**（unpack 只读 `:C`）。
- **ReduceProd 长度轴安全性（Q12 关键）**：`reduce_f16` 的 `_reduce_rows_inner`（`tools/xmnpu_ops.py:490`）按列独立归约——`output[o,c]` = 列 `c` 在 D=L 行上的乘积（f32 `tile_mul_f32` 树，`dense_f16_f32` 升频 → `dense_f32_f16` 回写）。padding 列 C..Cp-1 的输入为零（`pack_input` 零填充，`tools/xmnpu_lowering.py:7876`），其乘积为零，只落在不暴露的 padding 输出列；有效通道 :C 只读有效输入列，乘积不被 padding 污染。这与**通道轴 prod**（归约 C 时 padding 零会乘入结果，需 C%16==0）本质不同——后者仍 fail-closed。Q11 原 fail-closed 注释"padding 零污染乘积"只适用于通道轴，不适用于按列独立的长度轴。
- `keepdims=1` ready 元数据：`{"rank":4,"N":N,"H":1,"W":1,"C":C,"Cp":Cp,"ncl1d":True,"ncl_logical_shape":(N,C,1),"_logical_override":(N,C,1,1)}`；`keepdims=0`：`{"rank":2,"N":N,"H":1,"W":1,"C":C,"Cp":Cp}`（逻辑 `[N,C]`，物理 `[N,Cp]`）。
- 数值等级：mean/sum/prod 用 f32 累加/累乘（与既有 rank-4 路径一致），max/min 用 f16；prod 最终 `dense_f32_f16` 舍入到 f16（IEEE：溢出→inf、下溢→0，实测 300·300=90000→inf、0.001^33=1e-99→0）。identity-BN 下 max/min 精确（误差 0），随机仿射 BN 下 BN 输出先 round 到 f16 再归约。

## 3. 实现（仅改 `tools/xmnpu_lowering.py` + 新增测试）

`_lower_reduce`（约 line 3303 起）rank-3 NCL 分支（`elif rank == 3 and r.get("ncl1d")`，约 line 3467）：

- 入口 rank-3 解包按 `ncl1d` 区分：`N,C,L = in_shape`（NCL）vs `N,L,C`（NLC，既有）；
- 校验 lifted buffer 必须是 rank-4 `H=1` 且 `(N,W,C,Cp)==(N,L,C,Cp)`，否则 `E_LOWERING`（layout mismatch）；
- `na != {2}` → `E_LOWERING`（仅支持长度轴 `{2}`，keepdims 0/1，mean/sum/max/min/prod）；
- 空 axes（`na` 为空）且 ncl1d rank-3 → `E_LOWERING`（要求显式 `axes=[2]`/`[-1]`；全轴/空归约不支持）；
- `inner > MAX_DIM` 沿用既有 TMA row-stride 上限检查（`E_LOWERING`）；
- **Q12**：移除原 `mode == "prod"` 的 fail-closed；ReduceProd 复用同一 `xops.reduce(self, r["buf"], out_buf, "prod", outer=N, D=L, inner=Cp, dtype="f16")` 调用，keepdims 0/1 与 Mean/Sum/Max/Min 共用同一 ready 元数据/IO 机制；`na != {2}` 诊断文案改为 "for mean/sum/max/min/prod"；docstring NCL 条目补 prod 与按列独立说明；
- `LOWERING_OPS["ReduceProd"]` strategy 文案追加 "rank-3 NCL length axis {2} (keepdims 0/1)"。

复用既有共享 reduce 调用与 `logical_override`/`ncl_logical_shape` IO 机制，**未新增内核、未改 reduce 原语、未改 importer/IR 注册表**（ReduceProd 早已注册于 `tools/xmnpu_ir.py:533,643` 与 importer `_reduce_ctx`/`_op_ReduceProd`，`tools/xmnpu_onnx_importer.py:3938`）。

## 4. 明确 fail-closed（结构化诊断，禁止静默错算）

以下输入均 raise `XmnpuError`（code 见括号），测试逐一覆盖：

| 情形 | code | 说明 |
|---|---|---|
| 轴 `[1]`（C 轴归约） | `E_LOWERING` | NCL 仅支持长度轴 `{2}`（ReduceProd 亦然） |
| 轴 `[0]`（N 轴归约） | `E_LOWERING` | 同上 |
| 多轴 `{1,2}` / 全轴（omitted） | `E_LOWERING` | 仅单轴 `{2}`/`{-1}` |
| ReduceProd（非长度轴） | `E_LOWERING` | 长度轴 {2} 已支持（Q12）；C 轴 {1} 等仍拒绝 |
| ReduceL2 等未实现类型 | `E_LOWERING`/importer 拒绝 | 不在支持集 |
| 非 f16（f64/f32 输入） | `E_LOWERING`/`E_DTYPE` | 仅 f16 |
| 动态 shape | `E_DYNAMIC_SHAPE` | 仅静态 |
| rank-3 NLC 输入（非 ncl1d） | 走既有 NLC 路径 | 语义不变（非本任务范围） |
| 越界 axes（如 `[3]`） | `E_ATTR_VALUE`/`E_SHAPE_INFER` | importer/lowering 拒绝 |
| 非法 keepdims（如 2） | `E_ATTR_VALUE`/`E_LOWERING` | 仅 0/1 |
| C 或 L 或 N 超 `MAX_DIM` | `E_LOWERING` | TMA row-stride 上限 |

负例测试断言预期 code（`expect_err`），全部 PASS；无 fake PASS。

## 5. 测试

### 5.1 Q11：`tools/test_xmnpu_onnx_reduce_ncl1d.py`（460/460）

独立参考：**显式 per-(n,c) 循环 numpy fp32**（mean/sum 用 float64 累加；max/min NaN 传播），不依赖 ONNX Runtime。模型构建用 `onnx.helper`，opset 13。

覆盖矩阵：
- **N=1/2、C=5/8/16/17**（Cp 对齐 C=16 / 非对齐 C=5,8,17，防 padding 污染）、**L=1/3/7/33**、**keepdims 0/1**、**Mean/Sum/Max/Min**；
- 生产者链：**BN1d(identity)→Reduce**（主扫描）、**BN1d(随机仿射)→Reduce**、**Conv1d(k=1)→Reduce→Relu**、**Conv1d→Reduce(keepdims=0)→Add rank-2 常量**、**BN1d→Reduce→Relu**；
- `axes=[-1]` 与 `axes=[2]` 等价；NaN 传播（max/min 位置匹配）；
- IO 契约：输入 NCL/输出 NCL(kd=1)/NC(kd=0)；**padding 非污染**：输出通道数 == C；
- 负例 9 项（§4 全部情形；Q12 后 `neg ReduceProd` 改为断言 C 轴 {1} 仍拒绝，长度轴正例移至 §5.2）。

**最大误差（按类别）**：

| 类别 | max abs error | 容差 |
|---|---|---|
| 全用例 | **0.00446606**（conv_add） | — |
| bn_id_mean / bn_id_sum | 0.000488 / 0.00238 | 2e-2 |
| bn_id_max / bn_id_min | **0**（精确） | 0 |
| bn_rand_mean / bn_rand_sum | 0.000513 / 0.00162 | 2e-2 |
| bn_rand_max / bn_rand_min | 0.000932 / 0.000629 | 5e-3 |
| conv_relu_mean / conv_relu_sum | 0.000528 / 0.000316 | 2e-2 |
| bn_relu | 0.000374 | 2e-2 |
| axes_-1 | 8.26e-05 | 2e-2 |

### 5.2 Q12：`tools/test_xmnpu_onnx_reduceprod_ncl1d.py`（171/171，新增）

独立参考：**显式 per-(n,c) 循环 numpy fp64 乘积**（无 axis tricks），不依赖 ONNX Runtime。容差 `1e-4 + 2e-3·|ref|`（f16 舍入 ~0.5 ULP + f32 累乘误差，留 ~2 ULP 裕量）；conv_add 链容差计入乘积量级 `|rd|+|ref|`（防 rd 与 addc 抵消误判）。

覆盖矩阵：
- **N=1/2、C=5/8/16/17**（Cp 对齐/非对齐）、**L=1/3/7/33**、**keepdims 0/1**、ReduceProd；
- 值域：|x|∈[0.8,1.2]（乘积保持在 f16 范围：1.2^33≈2.7e2、0.8^33≈6e-4），注入零（乘积=0）与负通道（符号覆盖）；
- 生产者链：**BN1d(identity)→ReduceProd**（主扫描）、**BN1d(随机仿射)→ReduceProd**、**Conv1d(k=1)→ReduceProd→Relu**、**Conv1d→ReduceProd(kd=0)→Add rank-2 常量**、**BN1d→ReduceProd→Relu**；
- `axes=[-1]` 等价；**f16 范围边界**：大值 30·40·50=60000（<65504，精确）、溢出 300·300=90000→inf、下溢 0.001^33=1e-99→0、零乘积；
- IO 契约 + **padding 非污染**：输出通道数 == C（无 Cp 泄漏），逐用例断言；
- 负例 9 项（§4 全部情形，含非法 keepdims）。

**最大误差（按类别）**：

| 类别 | max abs error |
|---|---|
| 全用例 | **0.0256348**（bn_rand_prod_n2_c5_l33_kd1，f16 舍入） |
| bn_id_prod | 0.000653 |
| bn_rand_prod | 0.0256348 |
| bn_relu | 0.000854 |
| conv_relu_prod | 0.000358 |
| conv_add | 0.000291 |
| axes_-1 | 0.000259 |
| zero_prod | 0.000470 |
| large_val | **0**（60000 精确） |

bn_rand_prod 最大（0.0256）来自 L=33 随机仿射 BN 输出的 f16 舍入 + f32 累乘叠加，仍远低于容差；非 bug。

## 6. 回归（全绿，主机/离线）

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_lowering.py` | **311/311** |
| `tools/test_xmnpu_ir.py` | **36/36** |
| `tools/test_xmnpu_onnx_conv1d.py` | **13/13** |
| `tools/test_xmnpu_onnx_gap1d.py` | **111/0**（max_abs 0.000464） |
| `tools/test_xmnpu_onnx_gmp1d.py` | **76/76** |
| `tools/test_xmnpu_p1_lowering_extra.py` | **65/0** |
| `tools/test_xmnpu_onnx_reduce_ncl1d.py`（Q11） | **460/460** |
| `tools/test_xmnpu_onnx_reduceprod_ncl1d.py`（Q12 新增） | **171/171** |

`py_compile` 通过（`xmnpu_lowering.py` + 两个测试）。rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce 与 GlobalAveragePool/GlobalMaxPool 逐字节不变（lowering 311/311、gmp1d 76/76、gap1d 111/0、reduce_ncl1d 460/460 回归证实）。

> 回归需 `models/prepared/*.onnx` 与 `models/golden/*.npz`；worktree 内临时只读 symlink 自主仓链接，跑后已删除（`git status --short` 干净，无 symlink/tmp/__pycache__ 入库）。

## 7. 限制 / 未做项

- **仅长度轴 `{2}`/`{-1}`**：NCL 的 C 轴 `{1}`、N 轴 `{0}`、多轴、全轴归约显式拒绝（fail-closed），非静默错算（ReduceProd 亦然）。
- **ReduceProd 已支持**（NCL 长度轴 {2}，Q12）：f32 累乘、f16 输出（IEEE 溢出→inf、下溢→0）；padding 列只产生不暴露的 padding 输出列，有效通道不受污染。**通道轴 prod**（归约 C）仍要求 C%16==0（padding 零会乘入结果），NCL 长度轴路径不涉及。
- **仅 f16、静态 shape**：f64/f32、动态 shape 拒绝。
- **NCL 输入须来自 1-D 生产者**（Conv1d/BN1d lift 的 ncl1d rank-4 buffer）；直接 rank-3 图输入→Reduce 保持既有 NLC/linear 语义（不变）。
- **keepdims=0 输出为 rank-2 NC `[N,C]`**：物理 `[N,Cp]`，IO 只读 `:C`，padding 不泄入；下游若需 rank-2 NC 可直接消费。
- 未做真机验证（仅主机/离线）；未改 SDK/主仓/其他 worktree/importer/IR 注册表。

## 8. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_reduceprod_ncl1d"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_reduceprod_ncl1d.py   # 171/171（Q12 ReduceProd）
tools/mlvenv/bin/python tools/test_xmnpu_onnx_reduce_ncl1d.py       # 460/460（Q11 回归）
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py                # 311/311（需 mnist/golden symlink）
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_reduceprod_ncl1d.py tools/test_xmnpu_onnx_reduce_ncl1d.py
```

_最后更新：2026-12-28（task Q11 rank-3 NCL 长度轴 Reduce Mean/Sum/Max/Min + task Q12 ReduceProd，keepdims 0/1，仅主机/离线）。_

## Round 104 集成记录（2026-12-28）

- 集成分支/工作树：`flash/integrate-r104`（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r104`），基线 main `1bd8b47`（Round 103 校准提交，含 Round80–R103）。源分支 `qwen/reduce-ncl1d-l @ 8a6af50`（基线 `6e0a8f5` = Round 102 同步提交，已在 main；源分支未含 R103）。**仅 cherry-pick `8a6af50`** → worktree 提交 `2fff43a`；**未带 `6e0a8f5` 基线历史**；自动合并与 R103 InstanceNormalization 改动无冲突（R103/R102 lowering 全部内容与行为保留：in1d 45/45、gemm_transa 63/63、gemm_transa_dynamic 23/23 worst 0.006886）。
- 集成后 diff vs `1bd8b47` 恰 3 files **+822/-5**（`tools/xmnpu_lowering.py` +65/-5、新建 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 641 行/460 项、本笔记 121 行新建）；IR registry 87、`LOWERING_OPS` 49 不变；未改 `xmnpu_ir.py`/importer/registry/内核库/ELF/ABI、guard/preflight、阈值、默认行为、模型注册表。上文「未改 SDK/主仓/docs」为**源提交当时范围**；Round 104 集成轮按项目惯例补齐 README/工具链状态/验收注/同步记录与 SDK 镜像（见 `notes/xmnpu-p3-sdk-sync-20261228-r104.md`）。
- 集成验证（主机/离线，TMPDIR `.tmp_flash_r104`，日志 `.tmp_flash_r104/logs`）：`tools/test_xmnpu_onnx_reduce_ncl1d.py` **460/460 PASS**（全用例最大误差 `0.00446606`（conv_add）；负例全 fail-closed）；全量主机回归 **52 条目（51 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（含 in1d 45、bn1d 41、conv1d 13、gap1d 111、gmp1d 76、lowering 311、IR 36、passes 35、guard 209、preflight 65、gemm_transa 63、gemm_transa_dynamic 23、compile 32、robustness 40、ops_kernels 8、ULP `ulp_report` 23/23 PASS、`ulp_accum`/`ulp_phase1` PASS 等；详见同步记录 §5）。fixtures `models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 仅临时只读 symlink、跑后删除。
- 状态：**P1 主机 lowering 能力，仅主机/离线、未真机验证，不得写 device proven**；验收口径/阈值/guard/模型注册表结论不变。复现命令见上文「复现」节（将工作树路径换为 `flash_integration_r104` 或最终 main 即可）。

## Round 105 集成记录（2026-12-28）

- 集成分支/工作树：`flash/integrate-r105`（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r105`），基线 main `93e4195`（Round 104 校准提交，含 Round80–R104）。源分支 `qwen/reduceprod-ncl1d @ f0c6223`（父 `8a6af50` = Q11 源提交，基线 `6e0a8f5` = Round 102 同步提交已在 main；源分支未含 R104 集成同步）。**仅 cherry-pick `f0c6223`**；与 R104 后文件有 2 处内容冲突（`tools/xmnpu_lowering.py` 的 `LOWERING_OPS["ReduceProd"]` 行与旧 `ReduceProd` fail-closed 分支；本笔记末尾 R104 记录区），解决后取 Q12 内容并保留 R103 `InstanceNormalization` 行、本笔记 R104 记录与 Q11 全部内容 → worktree 提交 `c82736e`；**未带源分支基线历史**。自动合并保留 R103/R102 lowering 全部内容与行为（in1d 45/45、gemm_transa 63/63、gemm_transa_dynamic 23/23）。
- 集成后 diff vs `93e4195` 恰 **4 files +760/-42**（`tools/xmnpu_lowering.py` +8/-9、`tools/test_xmnpu_onnx_reduce_ncl1d.py` +12/-3、新建 `tools/test_xmnpu_onnx_reduceprod_ncl1d.py` 679 行/171 项、本笔记 +61/-30）；IR registry 87、`LOWERING_OPS` 49 不变；未改 `xmnpu_ir.py`/importer/registry/reduce 原语 `xmnpu_ops.reduce`/内核库/ELF/ABI、guard/preflight、阈值、默认行为、模型注册表。
- 集成验证（主机/离线，TMPDIR `.tmp_flash_r105`，日志 `.tmp_flash_r105/logs`）：`tools/test_xmnpu_onnx_reduceprod_ncl1d.py` **171/171 PASS**（全用例最大误差 `0.0256348`（`bn_rand_prod_n2_c5_l33_kd1`，f16 舍入，非 bug）；负例全 fail-closed）；旧测试 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 更新后仍 **460/460 PASS**；全量主机回归 **52 条目（51 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（含 prod1d 171、in1d 45、bn1d 41、conv1d 13、gap1d 111、gmp1d 76、globalmaxpool 86、lowering 311、IR 36、passes 35、guard 209、preflight 65、gemm_transa 63、gemm_transa_dynamic 23、compile 32、robustness 40、ops_kernels 8、ULP `ulp_report` 23/23、`ulp_accum`/`ulp_phase1` PASS 等；详见同步记录 §5）。fixtures `models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 仅临时只读 symlink、跑后删除。
- 状态：**P1 主机 lowering 能力，仅主机/离线、未真机验证，不得写 device proven**；验收口径/阈值/guard/模型注册表结论不变。文档/SDK 同步见 `notes/xmnpu-p3-sdk-sync-20261228-r105.md`。
