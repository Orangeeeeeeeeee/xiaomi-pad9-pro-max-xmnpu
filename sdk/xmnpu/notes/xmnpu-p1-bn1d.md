# P1 BatchNormalization：rank-3 NCL（1-D）主机 lowering（Stage A，2026-12-26）

状态：**本地 41/41 PASS**（`tools/test_xmnpu_onnx_bn1d.py`，主机/离线，f16 计算 vs 独立 numpy fp32 inference-BN 参考）。
**仅主机/离线**，不触设备/adb/su/NPU；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver；不做 README/SDK/docs 同步；不 push。
rank-4 NCHW BN 既有行为（含 f32 affine 精度语义）**逐字节不变**；GlobalAveragePool/Pool/Conv/Reduce 行为不变。
1-D 池化基线见 `notes/xmnpu-p1-pool1d.md`；GlobalMaxPool 见 `notes/xmnpu-p1-globalmaxpool.md`。

## 范围（本提交落地）

- worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_bn1d`，分支 `qwen/bn1d`，基线 main `7bd7670`。
- 集成（Round 88）：仅 cherry-pick `1422979` 到 main `d18f9fe`（`flash/integrate-r88`，提交 `7d8db32`）；`_init_state` rank-3 NCL 消费者元组与 R87 `GlobalMaxPool` 冲突，按语义并集为**七者**（见 `notes/xmnpu-p3-sdk-sync-20261226-r88.md`）。下文行号以集成后 `tools/xmnpu_lowering.py` 为准（相对分支基线整体后移约 2 行）。
- **Stage A**：`BatchNormalization` rank-3 **NCL** `[N,C,L]` 主机 lowering（1-D，H=1）。约束：**f16 计算、`training_mode=0`（inference only）、静态 shape、`N>=1`、单输出 Y**；`scale/B/mean/var` 为常量 `[C]`，dtype 与输入一致（遵循现有 importer/IR 约束）。
- 输出逻辑 `[N,C,L]`、物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`（`PAD_ALIGN=16`，f16 行 16B 对齐）。
- **复用而非复制**：rank-3 NCL 经 `_init_state` 图输入 lift 升维到 rank-4 `[N,C,1,L]`（物理 `[N,1,L,Cp]`），standalone BN 在 lifted NHWC buffer 上跑**与 rank-4 完全相同的 f32 affine**（`dense_f16_f32 → tile_mul_f32 → tile_add_f32 → dense_f32_f16`，full32 向量按 `N*H*W=N*L` 重复）。**未新增 ELF/kernel/runtime/plan ABI**。
- 图输入/输出注册与物理布局沿用现有 rank-3 NCL（ncl1d）契约（`_io_entry`/`pack_input`/`unpack_output`，Stage C 已支持）。

### 为何升维复用 rank-4 路径（决策依据）

- rank-3 NCL 的物理 buffer 与 rank-4 lifted `[N,C,1,L]` 的 NHWC 物理布局**逐字节相同**（`[N,1,L,Cp]`）；BN 是逐通道仿射，与空间维 H/W 无关。故在 lifted buffer 上以 `H=1, W=L` 跑同一 f32 affine，即可得到与 rank-4 一致的数值语义。
- 实测 **rank-3 与 rank-4 `[N,C,1,L]` 同仿射的物理输出逐位一致**（`np.array_equal == True`，误差 0.0），证明复用未引入额外舍入。
- 不新增 rank-3 专用 kernel/plan：仅扩展 `_lower_standalone_bn` 的 rank 分支 + `_init_state` lift tuple，最小增量。

## 公式（inference，与 importer/lowering 一致）

ONNX inference BN：`y = (x - mean) / sqrt(var + eps) * scale + bias`。
lowering 预计算（`tools/xmnpu_lowering.py:570-572`，rank-agnostic）：

```
inv = 1.0 / sqrt(var + eps)
sc  = scale * inv          # float32
sh  = bias - mean * sc     # float32
y   = x * sc + sh          # f32 affine，最终 dense_f32_f16 单次舍入回 f16
```

importer 折叠参考（`tools/xmnpu_onnx_importer.py:3438-3444`）用同一公式在 float32/float64 计算后 cast 回输入 dtype；测试参考 `_ref_bn` 用 fp32 公式再 cast f16 对拍。

## 实现（`tools/xmnpu_lowering.py`，+88/-12）

1. **`_init_state` rank-3 ncl_lift tuple**（`:483-485`，`BatchNormalization` 在 `:485`）：消费者元组加入 `"BatchNormalization"`（Qwen 分支基线 5→6；集成后 main 为**七者**：`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`，保留 R87 `GlobalMaxPool`）。rank-3 BN 图输入（NCL `[N,C,L]`）lift 到 rank-4 `[N,C,1,L]` 物理 `[N,1,L,Cp]`，使 standalone BN 的 f32 affine 跑在 lifted NHWC 上。**最小增量**：仅在既有消费者之后追加一个算子名，未改 lift 逻辑本身。
2. **新增 `_ncl_operand_ready_for_bn(node, operand, N, C, L, Cp)`**（`:2743-2796`）：校验 rank-3 NCL 操作数是 lifted NCL buffer，接受两种 ncl1d ready 约定——rank-4 lifted `[N,C,1,L]`（H==1，图输入 lift/Conv1d 输出/standalone BN 输出）与 rank-3 GAP 输出 `[N,C,1]`（H==W==L==1，物理 `[N,1,1,Cp]`）；几何 `(N,C,L)` 与 `Cp` 不匹配 fail-closed（`E_SHAPE_INFER`/`E_LOWERING`）；NLC rank-3 输入显式拒绝（hint 指明改写 NCL）。
3. **`_lower_standalone_bn` 扩展**（`:2798-2862`）：rank-4 走原 `_operand_ready_same`（路径不变）；rank-3 走 `_ncl_operand_ready_for_bn`，`H,W=1,L`，`ncl1d=True`；共享同一 f32 affine emit；末尾 ready 注册按 `ncl1d` 分支（rank-3 记 `logical_shape=(N,C,1,W)` + `ncl_logical_shape=out_shape`）。**rank-4 emit 序列与 ready 条目逐字节不变**。
4. **模块 docstring**（`:26-30`）+ **`LOWERING_OPS` BN strategy**（`:181`）+ **未支持 op hint**（`:6552`）：补 rank-3 NCL standalone 说明。

### importer 未改动（语义保持）

- `tools/xmnpu_onnx_importer.py` 的 `_op_BatchNormalization`（`:3399-3446`）已支持 rank>=1、5 输入、`training_mode=0` 门禁、`epsilon>=0` 门禁、scale/B/mean/var dtype==输入 dtype、shape==`[C]`、单输出。本提交**未改 importer**；shape 推理/dtype 门禁/属性门禁保持原样。lowering 仅在 rank-3 分支落地 standalone，rank-2/rank-5 在 lowering 层 fail-closed。

### BN 折叠（post/pre-conv）rank-agnostic，未改

- BN 折叠逻辑（`tools/xmnpu_lowering.py:530-611`）只改 conv 权重/bias，**与 rank 无关**，基线即支持 rank-3 NCL 的 Conv1d→BN（post-fold）与 BN→Conv1d（pre-fold，无 padding 时）。本提交**未改融合框架**；测试确认 rank-3 post-conv BN 折叠（`folded_bn=1`）与 BN→Conv1d 均正常。standalone 路径（无相邻 Conv 可折叠）才是本提交新增的 rank-3 支持。

### fail-closed 门禁（显式结构化错误码，不崩溃/不静默截断/不忽略属性）

| 条件 | 错误码 | 触发点 / 消息要点 |
|---|---|---|
| `training_mode=1` | `E_ATTR_VALUE` | importer：`training_mode=1 is not supported in v1 (inference only)`（ONNX opset-13 schema 无 training_mode，需 `validate=False` 构造才触达） |
| `epsilon < 0` | `E_ATTR_VALUE` | importer：`epsilon must be >= 0` |
| scale/B/mean/var 长度 != C | `E_SHAPE_INFER` | importer：`shape [...] must be [C]` |
| scale/B/mean/var dtype != 输入 dtype | `E_DTYPE` | importer：`dtype ... must match input dtype` |
| 非常量 scale/B/mean/var | `E_LOWERING` | lowering：BN 操作数须常量（`_const_array`） |
| 错误输出 shape（声明与推理不符） | `E_SHAPE_INFER` | importer shape 推理门禁 |
| rank-2 / rank-5 输入 | `E_LOWERING` | `_lower_standalone_bn`：`output rank=%d unsupported`（rank-5 亦在图输入 rank 门禁先拒） |
| NLC rank-3 `[N,L,C]` 输入 | `E_LOWERING` | `_ncl_operand_ready_for_bn`：`NLC rank-3 input is not supported`（hint 指明改写 NCL） |
| lifted buffer 几何/Cp 不匹配 | `E_SHAPE_INFER` | `_ncl_operand_ready_for_bn`：`NCL geometry ... != output` |
| f64 输入 | `E_LOWERING` | 图输入 dtype 门禁：`unsupported dtype 'f64'` |
| 动态（未解析）shape | `E_DYNAMIC_SHAPE` | importer：`unresolved dynamic dimension(s)` |

> 无任何静默截断/忽略属性/半成品扩展；所有不支持分支均结构化 fail-closed。extra outputs / training_mode 由 importer/IR 处理，保持原状。

## 精度与误差

- **f16 计算**：图 f16 输入 staging 后转 f32 做 affine，最终 `dense_f32_f16` 单次舍入回 f16。参考为 fp32 inference-BN 公式再 cast f16。
- 实测最大绝对误差（`tools/test_xmnpu_onnx_bn1d.py`，seed=123，对拍 fp32 参考 cast f16）：

| 用例 | N | C | L | Cp | max_abs_err |
|---|---|---|---|---|---|
| basic | 1 | 4 | 5 | 16 | 0.000977 |
| N2 | 2 | 3 | 7 | 16 | 0.001953 |
| N3 对齐（Cp==C） | 3 | 16 | 1 | 16 | 0.001953 |
| padding（Cp>C） | 2 | 5 | 6 | 16 | 0.001953 |
| L=33 | 1 | 8 | 33 | 16 | 0.001953 |
| L=1 奇数 C | 1 | 7 | 1 | 16 | 0.000488 |

- 误差量级 ~1–2 f16 ULP（f16 在 1.0 附近 ULP≈0.000977），来源为输入 f16 staging 舍入 + f32 affine，符合 f16 ≤1–2 ULP 约定。
- **rank-3 vs rank-4 `[N,C,1,L]` 同仿射物理输出逐位一致**（误差 0.0），证明复用 rank-4 f32 affine 未引入额外舍入。
- 极值/负值用例（±1000、±65000、±1e-6 等）：f16 饱和处用 finite 掩码比对，有限元素 max_abs_err < 2.0。

## 限制（Stage A 明确不支持，fail-closed）

- rank-2 / rank-5 输入；NLC rank-3 `[N,L,C]` 布局；f64/f32 compile（图输入须 f16）；动态 shape；`training_mode=1`；`spatial != 1`；extra outputs。
- **BN→逐点链在 rank-3 已部分支持（Round 89 更新，`notes/xmnpu-p1-ncl1d-act.md`，main `ac2968b`）**：BN 输出（rank-4 ncl1d lifted buffer）现可接 `Relu`（及同路径一元激活 `Neg`/`Abs`/`Clip`/`LeakyRelu`/`HardSigmoid`/`HardSwish`）与 `Add`/`Sub`/`Mul`（两个 ncl1d 同形张量、一个 ncl1d + 常量标量广播，以及常量 `[C,1]`/`[1,C,1]` 通道偏置广播；**Round 90 补齐通道偏置**）；**其他非标量广播（NCL 位置/批次广播等）仍不支持**，fail-closed（`E_LOWERING`/`E_SHAPE_INFER`）；`GAP1d→Relu` 仅 `L==1`；rank5/f64/f32 compile/动态 shape/NLC-NCL 混用 fail-closed。R88 原“`_lower_elementwise`/`_f32_activation_layout` 不接受 ncl1d lifted buffer”的限制已由 R89 解除；R88 以 BN→BN 链验证链式幂等的记录保留为历史。
- Conv1d 相邻 BN 折叠（post/pre-conv）基线即 rank-agnostic 支持，本提交未扩展其 rank-3 专用形态（折叠只改 conv 权重，无需 rank-3 专用 lowering）。

## 测试证据

- **新增** `tools/test_xmnpu_onnx_bn1d.py`：**41 passed, 0 failed**。覆盖：basic/N2/N3 对齐/Cp padding+零填充/L 变体（1/2/5/7/33）/epsilon（0/1e-5/0.1）/极值负值/identity/链式 BN（standalone，folded_bn=0）/rank-3 vs rank-4 逐位/post-conv BN 折叠/BN→Conv1d/GAP→BN/f16 图输入/pack_input byte size/unpack_output shape+dtype/pack-unpack roundtrip + 11 负例（training_mode=1、scale 错长、scale dtype、错输出 shape、rank-5、rank-2、f64、eps<0、非常量 scale、动态、NLC rank-3）。
- **基线回归（不退化）**：`test_xmnpu_ir.py` 36/36、`test_xmnpu_lowering.py` 311/311、`test_xmnpu_onnx_globalmaxpool.py` 86/86、`test_xmnpu_onnx_pool1d.py` 144/144、`test_xmnpu_io_ncl1d.py` 52/52、`test_xmnpu_onnx_conv1d.py` 13/13、`test_xmnpu_onnx_conv1d_batch.py` 19/19、`test_xmnpu_onnx_conv_batch.py` 15/15、`test_xmnpu_p1_conv_diagnostics.py` 6/6；`py_compile` OK。
- fixtures：`models/prepared`、`models/golden/*.npz` 临时只读 symlink（跑完删除，不提交）。

## 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_bn1d"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_bn1d.py          # 41/41
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py           # 311/311（需 models/prepared+golden symlink）
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_bn1d.py
```
