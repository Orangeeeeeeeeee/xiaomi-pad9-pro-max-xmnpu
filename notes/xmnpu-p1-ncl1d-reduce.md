# P1 Reduce rank-3 NCL 长度轴支持（task Q11）：ReduceMean/Sum/Max/Min `[N,C,L]` axis=2/-1，keepdims 0/1（2026-12-28）

状态：**本地 460/460 PASS**（`tools/test_xmnpu_onnx_reduce_ncl1d.py`，主机/离线，f16 计算 vs 独立显式循环 numpy fp32 参考）。全用例最大误差 **0.00446606**（`conv_add` 链：Conv1d→Reduce→Add）。
**仅主机/离线**；未触设备/adb/su/NPU；不改 guard/preflight/阈值/ELF/内核库/SDK/主仓/其他 worktree；不 push。
基线：worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_reduce_ncl1d`，分支 `qwen/reduce-ncl1d-l`，基线 `6e0a8f5`（Round102 Q9）。
rank-3 NCL 1D 基线见 `notes/xmnpu-p1-ncl1d-pool-ext.md`（池化）、`notes/xmnpu-p1-io-ncl1d.md`（IO）；rank-3 NLC reduce 基线见 `notes/xmnpu-p1-reduce-nlc.md`；rank-4 2D reduce 基线见 `notes/xmnpu-p1-reduce.md`。**本提交不改 rank-4 NCHW / rank-3 NLC / rank-2 NC 既有 Reduce 语义，也不改 GlobalAveragePool/GlobalMaxPool**（逐字节回归，见 §6）。

## 1. 结论

在现有 P1 `ReduceMean/ReduceSum/ReduceMax/ReduceMin` lowering 上补齐 **rank-3 NCL**（ncl1d lifted `[N,C,L]`）输入的
**长度轴（logical axis 2 / -1）** 归约，`keepdims=0/1`：

- 输入逻辑 `[N,C,L]`，物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`），f16、静态、N≥1、C≥1、L≥1；
- 单轴 `axes=[2]` 或 `[-1]`（二者等价）；
- `keepdims=1` → 逻辑 `[N,C,1]`（NCL，ncl1d 标记，物理 `[N,1,1,Cp]`，`ncl_logical_shape=(N,C,1)`）；
- `keepdims=0` → 逻辑 `[N,C]`（rank-2 NC，物理 `[N,Cp]`；**padding 通道 C..Cp-1 不泄入结果/IO**，unpack 只读 `:C`）；
- 复用现有 `xmnpu_ops.reduce` 内核（`reduce_f16`）：`outer=N`、`D=L`、`inner=Cp`，与 rank-3 NCL GlobalMaxPool 同一原语/语义；
- 四算子 **Mean/Sum/Max/Min 全部完成**（无 fail-closed 降级）；ReduceProd 在 NCL 长度轴显式拒绝（padding 零会污染乘积）。

## 2. 语义与物理布局

- ONNX Reduce 系列对 rank-3 NCL 输入 `(N,C,L)`、`axes=[2]`（或 `[-1]`）的语义是按每个 `(n,c)` 对 L 个元素归约；`keepdims=1` 保留为 `(N,C,1)`，`keepdims=0` 为 `(N,C)`。
- NCL 输入来自 1-D 生产者（Conv1d/BN1d）lift 出的 **ncl1d rank-4 物理缓冲 `[N,1,L,Cp]`**（`H=1`、`W=L`、`Cp=align16(C)`）。`xmnpu_ops.reduce(outer=N, D=L, inner=Cp)` 把每个 batch 组的 L 行按 Cp 列归约，产出 `[N,Cp]`，其中列 `c` 是逻辑通道 `c` 在 L 上的归约；列 `C..Cp-1` 归约的是零 padding（sum/mean→0，max/min→0），**无害且不被 IO 暴露**（unpack 只读 `:C`）。
- `keepdims=1` ready 元数据：`{"rank":4,"N":N,"H":1,"W":1,"C":C,"Cp":Cp,"ncl1d":True,"ncl_logical_shape":(N,C,1),"_logical_override":(N,C,1,1)}`；`keepdims=0`：`{"rank":2,"N":N,"H":1,"W":1,"C":C,"Cp":Cp}`（逻辑 `[N,C]`，物理 `[N,Cp]`）。
- 数值等级：mean/sum 用 f32 累加（与既有 rank-4 路径一致），max/min 用 f16；identity-BN 下 max/min 精确（误差 0），随机仿射 BN 下 BN 输出先 round 到 f16 再归约，max/min 带 ≤0.5 ULP。

## 3. 实现（仅改 `tools/xmnpu_lowering.py` + 新增测试）

`_lower_reduce`（约 line 3303 起）新增 rank-3 NCL 分支（`elif rank == 3 and r.get("ncl1d")`，约 line 3467）：

- 入口 rank-3 解包按 `ncl1d` 区分：`N,C,L = in_shape`（NCL）vs `N,L,C`（NLC，既有）；
- 校验 lifted buffer 必须是 rank-4 `H=1` 且 `(N,W,C,Cp)==(N,L,C,Cp)`，否则 `E_LOWERING`（layout mismatch）；
- `na != {2}` → `E_LOWERING`（仅支持长度轴 `{2}`，keepdims 0/1，mean/sum/max/min）；
- `mode == "prod"` → `E_LOWERING`（ReduceProd 在 NCL 长度轴不支持，padding 零污染乘积）；
- 空 axes（`na` 为空）且 ncl1d rank-3 → `E_LOWERING`（要求显式 `axes=[2]`/`[-1]`；全轴/空归约不支持）；
- `inner > MAX_DIM` 沿用既有 TMA row-stride 上限检查（`E_LOWERING`）；
- `LOWERING_OPS` 四条 reduce strategy 文案追加 "rank-3 NCL length axis {2} (keepdims 0/1)"。

复用既有共享 reduce 调用（`xops.reduce(self, r["buf"], out_buf, mode, outer, D, inner, dtype="f16")`）与 `logical_override`/`ncl_logical_shape` IO 机制，**未新增内核、未改 reduce 原语**。

## 4. 明确 fail-closed（结构化诊断，禁止静默错算）

以下输入均 raise `XmnpuError`（code 见括号），测试逐一覆盖：

| 情形 | code | 说明 |
|---|---|---|
| 轴 `[1]`（C 轴归约） | `E_LOWERING` | NCL 仅支持长度轴 `{2}` |
| 轴 `[0]`（N 轴归约） | `E_LOWERING` | 同上 |
| 多轴 `{1,2}` / 全轴（omitted） | `E_LOWERING` | 仅单轴 `{2}`/`{-1}` |
| ReduceProd | `E_LOWERING` | padding 零污染乘积 |
| ReduceL2 等未实现类型 | `E_LOWERING`/importer 拒绝 | 不在支持集 |
| 非 f16（f64/f32 输入） | `E_LOWERING`/`E_DTYPE` | 仅 f16 |
| 动态 shape | `E_DYNAMIC_SHAPE` | 仅静态 |
| rank-3 NLC 输入（非 ncl1d） | 走既有 NLC 路径 | 语义不变（非本任务范围） |
| 越界 axes（如 `[3]`） | `E_ATTR_VALUE`/`E_SHAPE_INFER` | importer/lowering 拒绝 |
| C 或 L 或 N 超 `MAX_DIM` | `E_LOWERING` | TMA row-stride 上限 |

负例测试断言预期 code（`expect_err`），全部 PASS；无 fake PASS。

## 5. 测试（`tools/test_xmnpu_onnx_reduce_ncl1d.py`，460/460）

独立参考：**显式 per-(n,c) 循环 numpy fp32**（mean/sum 用 float64 累加；max/min NaN 传播），不依赖 ONNX Runtime。模型构建用 `onnx.helper`，opset 13。

覆盖矩阵：
- **N=1/2、C=5/8/16/17**（Cp 对齐 C=16 / 非对齐 C=5,8,17，防 padding 污染）、**L=1/3/7/33**、**keepdims 0/1**、**Mean/Sum/Max/Min**；
- 生产者链：**BN1d(identity)→Reduce**（主扫描，identity 保值精确）、**BN1d(随机仿射)→Reduce**、**Conv1d(k=1)→Reduce→Relu**、**Conv1d→Reduce(keepdims=0)→Add rank-2 常量**、**BN1d→Reduce→Relu**；
- `axes=[-1]` 与 `axes=[2]` 等价；NaN 传播（max/min 位置匹配）；
- IO 契约：输入 NCL `[N,C,L]`/NHWC `[N,1,L,Cp]`/channel_pad；输出 keepdims=1→NCL `[N,C,1]`/NHWC `[N,1,1,Cp]`，keepdims=0→NC `[N,C]`；
- **padding 非污染**：输出通道数 == C（无 Cp 泄漏），逐用例断言；
- 负例 9 项（§4 全部情形）。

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

conv_add 最大（0.00447）来自 Conv1d 本身 f16 舍入 + Reduce f32 累加叠加，仍远低于 2e-2 容差。

## 6. 回归（全绿，主机/离线）

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_lowering.py` | **311/311** |
| `tools/test_xmnpu_ir.py` | **36/36** |
| `tools/test_xmnpu_onnx_conv1d.py` | **13/13** |
| `tools/test_xmnpu_onnx_gap1d.py` | **111/0**（max_abs 0.000464） |
| `tools/test_xmnpu_onnx_gmp1d.py` | **76/76** |
| `tools/test_xmnpu_p1_lowering_extra.py` | **65/0** |
| `tools/test_xmnpu_onnx_reduce_ncl1d.py`（新增） | **460/460** |

`py_compile` 通过（`xmnpu_lowering.py` + 测试）。rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce 与 GlobalAveragePool/GlobalMaxPool 逐字节不变（lowering 311/311、gmp1d 76/76、gap1d 111/0 回归证实）。

> 回归需 `models/prepared/*.onnx` 与 `models/golden/*.npz`；worktree 内临时只读 symlink 自主仓链接，跑后已删除（`git status --short` 干净，无 symlink/tmp/__pycache__ 入库）。

## 7. 限制 / 未做项

- **仅长度轴 `{2}`/`{-1}`**：NCL 的 C 轴 `{1}`、N 轴 `{0}`、多轴、全轴归约显式拒绝（fail-closed），非静默错算。
- **ReduceProd 不支持**（NCL 长度轴）：padding 零会污染乘积；显式 `E_LOWERING`。
- **仅 f16、静态 shape**：f64/f32、动态 shape 拒绝。
- **NCL 输入须来自 1-D 生产者**（Conv1d/BN1d lift 的 ncl1d rank-4 buffer）；直接 rank-3 图输入→Reduce 保持既有 NLC/linear 语义（不变）。
- **keepdims=0 输出为 rank-2 NC `[N,C]`**：物理 `[N,Cp]`，IO 只读 `:C`，padding 不泄入；下游若需 rank-2 NC 可直接消费。
- 未做真机验证（仅主机/离线）；未改 SDK/主仓/其他 worktree。

## 8. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_reduce_ncl1d"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_reduce_ncl1d.py     # 460/460
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py              # 311/311（需 mnist/golden symlink）
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_reduce_ncl1d.py
```

_最后更新：2026-12-28（task Q11，rank-3 NCL 长度轴 Reduce Mean/Sum/Max/Min，keepdims 0/1，仅主机/离线）。_

## Round 104 集成记录（2026-12-28）

- 集成分支/工作树：`flash/integrate-r104`（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r104`），基线 main `1bd8b47`（Round 103 校准提交，含 Round80–R103）。源分支 `qwen/reduce-ncl1d-l @ 8a6af50`（基线 `6e0a8f5` = Round 102 同步提交，已在 main；源分支未含 R103）。**仅 cherry-pick `8a6af50`** → worktree 提交 `2fff43a`；**未带 `6e0a8f5` 基线历史**；自动合并与 R103 InstanceNormalization 改动无冲突（R103/R102 lowering 全部内容与行为保留：in1d 45/45、gemm_transa 63/63、gemm_transa_dynamic 23/23 worst 0.006886）。
- 集成后 diff vs `1bd8b47` 恰 3 files **+822/-5**（`tools/xmnpu_lowering.py` +65/-5、新建 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 641 行/460 项、本笔记 121 行新建）；IR registry 87、`LOWERING_OPS` 49 不变；未改 `xmnpu_ir.py`/importer/registry/内核库/ELF/ABI、guard/preflight、阈值、默认行为、模型注册表。上文「未改 SDK/主仓/docs」为**源提交当时范围**；Round 104 集成轮按项目惯例补齐 README/工具链状态/验收注/同步记录与 SDK 镜像（见 `notes/xmnpu-p3-sdk-sync-20261228-r104.md`）。
- 集成验证（主机/离线，TMPDIR `.tmp_flash_r104`，日志 `.tmp_flash_r104/logs`）：`tools/test_xmnpu_onnx_reduce_ncl1d.py` **460/460 PASS**（全用例最大误差 `0.00446606`（conv_add）；负例全 fail-closed）；全量主机回归 **52 条目（51 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（含 in1d 45、bn1d 41、conv1d 13、gap1d 111、gmp1d 76、lowering 311、IR 36、passes 35、guard 209、preflight 65、gemm_transa 63、gemm_transa_dynamic 23、compile 32、robustness 40、ops_kernels 8、ULP `ulp_report` 23/23 PASS、`ulp_accum`/`ulp_phase1` PASS 等；详见同步记录 §5）。fixtures `models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 仅临时只读 symlink、跑后删除。
- 状态：**P1 主机 lowering 能力，仅主机/离线、未真机验证，不得写 device proven**；验收口径/阈值/guard/模型注册表结论不变。复现命令见上文「复现」节（将工作树路径换为 `flash_integration_r104` 或最终 main 即可）。