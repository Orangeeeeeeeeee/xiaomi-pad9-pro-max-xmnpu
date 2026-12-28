# P1 InstanceNormalization：rank-3 NCL（1-D）主机 lowering（Stage A，2026-12-28）

状态：**本地 45/45 PASS**（`tools/test_xmnpu_onnx_instancenorm1d.py`，主机/离线，f16 计算 vs 独立 numpy fp32 IN 参考 + onnx ReferenceEvaluator 对拍）。
**仅主机/离线**，不触设备/adb/su/NPU；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver；不做 README/SDK/docs 同步；不 push。
rank-4 NCHW InstanceNormalization 既有行为**逐字节不变**（rank-3 分发前置，rank-4 路径与 `channel_const` 闭包提取后消息/逻辑不变）；Conv/Pool/BN/Reduce 行为不变。
1-D BN 基线见 `notes/xmnpu-p1-bn1d.md`；NCL IO 契约见 `notes/xmnpu-p1-io-ncl1d.md`。

## 范围（本提交落地）

- worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_instancenorm1d`，分支 `qwen/instancenorm1d`，基线 main `2b59136`。
- **Stage A**：ONNX `InstanceNormalization`（opset 13–17，推理）rank-3 **NCL** `[N,C,L]` 主机 lowering（1-D，H=1）。约束：**f16 计算、静态 shape、`N>=1`、单输出 Y**；`scale`/`B` 为常量 rank-1 `[C]`，dtype 与输入一致（遵循现有 importer/IR 约束）；`epsilon` 默认 `1e-5`（opset 13–15 schema 无 epsilon 属性，opset 16+ 携带）。
- 输出逻辑 `[N,C,L]`、物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`（`PAD_ALIGN=16`，f16 行 16B 对齐）。
- **复用而非复制**：rank-3 NCL 经 `_init_state` 图输入 lift 升维到 rank-4 `[N,C,1,L]`（物理 `[N,1,L,Cp]`），在 lifted NHWC buffer 上跑 `xmnpu_ops.instance_norm_f16`（`H=1, W=L`）。**未新增 ELF/kernel/runtime/plan ABI/guard/默认行为**。
- 图输入/输出注册与物理布局沿用现有 rank-3 NCL（ncl1d）契约（`_io_entry`/`pack_input`/`unpack_output`）。

### 为何升维复用 rank-4 路径（决策依据）

- rank-3 NCL 的物理 buffer 与 rank-4 lifted `[N,C,1,L]` 的 NHWC 物理布局**逐字节相同**（`[N,1,L,Cp]`）；IN 的逐 (n,c) 归约只依赖空间维，与 H/W 的具体取值无关。故在 lifted buffer 上以 `H=1, W=L` 跑同一 `instance_norm_f16`，其 per-(n,c) f32 mean/var 在 `H*W=L` 上归约**恰好等于 1-D 在 L 上的归约**，仿射为同一常量 f16 scale/B pass。
- 实测 **rank-3 与 rank-4 `[N,C,1,L]` 同 scale/B 的物理输出逐位一致**（`np.array_equal == True`，误差 0.0），证明复用未引入额外舍入。
- 不新增 rank-3 专用 kernel/plan：仅扩展 `_lower_instance_norm` 的 rank 分支 + `_init_state` lift tuple，最小增量。

## 公式（推理，与 importer/lowering/参考一致）

ONNX InstanceNormalization：每 (n,c) 在空间维上求 mean 与**有偏（总体）方差** var，再
`y = (x - mean) / sqrt(var + eps) * scale[c] + bias[c]`。
- rank-3 NCL：mean/var 在 L 上归约（每 (n,c) 一个标量）。
- `instance_norm_f16` 内部：`dense_f16_f32` → f32 reduce/tree 求 mean/var → 分段 rsqrt → tile 仿射（f32）→ `dense_f32_f16` 单次舍入回 f16；仅最终 store 舍入。
- importer 折叠参考（`tools/xmnpu_onnx_importer.py:3474-3485`）用同一公式在 float32/float64 计算（`axes=range(2,ndim)`，有偏方差 `((xf-mu)**2).mean`）后 cast 回输入 dtype；测试参考 `_ref_in` 用 fp32 公式再 cast f16 对拍。

## 实现（`tools/xmnpu_lowering.py`，+172/-30）

1. **`_init_state` rank-3 ncl_lift tuple**（`:508-512`）：消费者元组加入 `"InstanceNormalization"`（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`/`InstanceNormalization` 共八者）。rank-3 IN 图输入（NCL `[N,C,L]`）lift 到 rank-4 `[N,C,1,L]` 物理 `[N,1,L,Cp]`。**最小增量**：仅在既有消费者之后追加一个算子名，未改 lift 逻辑本身。
2. **提取 `_instance_norm_channel_const(node, out, role, slot, C, Cp)`**（`:3628-3654`）：原 rank-4 内嵌闭包 `channel_const` 提为方法，供 rank-4/rank-3 共用；**错误码与消息逐字节不变**（rank-4 行为不变）。常量校验：缺失输入 `E_LOWERING`、非常量 `E_LOWERING`、shape != `[C]` `E_SHAPE_INFER`；零填充到 `Cp` 的 f16 hex buffer。
3. **新增 `_ncl_operand_ready_for_in(node, operand, N, C, L, Cp)`**（`:3656-3709`）：校验 rank-3 NCL 操作数是 lifted NCL buffer，接受两种 ncl1d ready 约定——rank-4 lifted `[N,C,1,L]`（H==1，图输入 lift/Conv1d/Pool1d/BN1d/激活链输出）与 rank-3 GAP 输出 `[N,C,1]`（H==W==L==1，物理 `[N,1,1,Cp]`）；几何 `(N,C,L)` 与 `Cp` 不匹配 fail-closed（`E_SHAPE_INFER`/`E_LOWERING`）；NLC rank-3 输入显式拒绝（hint 指明改写 NCL）。仿照 1-D BN 的 `_ncl_operand_ready_for_bn`。
4. **新增 `_lower_instance_norm_ncl1d(node, out, out_shape, in_shape)`**（`:3711-3773`）：rank-3 NCL 分发。校验 out_shape rank3 且 ==in_shape（否则 `E_LOWERING`）；`N,C,L>=1`（否则 `E_SHAPE_INFER`）；`eps=float(attrs.get("epsilon",1e-5))` 非有限或 `<=0` → `E_LOWERING`（消息同 rank-4）；`Cp=_align(C)`；**超限守卫** `N*L*Cp > 512*65535` → `E_LOWERING`（镜像 `xmnpu_ops` expand-time dense-cvt dispatch 限制 `total*cp > 512*65535`，`tools/xmnpu_ops.py:1043`，使超限在 lowering 层结构化失败而非 IR 展开时抛 SystemExit）；`_ncl_operand_ready_for_in` + `_instance_norm_channel_const`；emit `xops.instance_norm_f16(self, r["buf"], out_buf, N, C, 1, L, epsilon=eps, scale=..., bias=..., cp=Cp, dtype="f16")`（try/except SystemExit→`E_LOWERING`）；ready 注册 `{"rank":4,"N","H":1,"W":L,"C","Cp","logical_shape":(N,C,1,L),"ncl1d":True,"ncl_logical_shape":(N,C,L)}`；`stats["instance_norm_ops"]+=1`。
5. **`_lower_instance_norm` rank-3 分发**（`:3775-3782`）：开头 `if len(in_shape)==3: self._lower_instance_norm_ncl1d(...); return`；rank-4 NCHW 路径（`:3783+`）**逐字节不变**（仅 `channel_const` 闭包改为方法调用，消息一致）。
6. **模块 docstring**（`:31-37`）+ **`LOWERING_OPS` IN strategy**（`:177`）+ **未支持 op hint**（`:7534`）：补 rank-3 NCL 说明。

### importer 未改动（语义保持）

- `tools/xmnpu_onnx_importer.py` 的 `_op_InstanceNormalization`（`:3446-3487`）已支持 rank>=3、3 输入（x/scale/B）、`epsilon` 默认 `1e-5`、`epsilon<0` 门禁、scale/B dtype==输入 dtype、scale/B shape==`[C]`、单输出。本提交**未改 importer**；shape 推理/dtype 门禁/属性门禁保持原样。lowering 仅在 rank-3 分支落地 NCL，rank-2 在 importer 层（`E_SHAPE_INFER` "input rank must be >= 3"）、rank-5 在 lowering 层 fail-closed。

### fail-closed 门禁（显式结构化错误码，不崩溃/不静默截断/不忽略属性）

| 条件 | 错误码 | 触发点 / 消息要点 |
|---|---|---|
| 输入 rank < 3（rank-2） | `E_SHAPE_INFER` | importer：`input rank must be >= 3 (N, C, spatial...)` |
| 输入 rank >= 5（rank-5） | `E_LOWERING` | lowering rank-4 路径：`rank-4 NCHW input with unchanged output shape required` |
| NLC rank-3 布局（无 ncl1d 标记） | `E_LOWERING` | `_ncl_operand_ready_for_in`：`must be an NCL [N,C,L] tensor ... NLC rank-3 input is not supported`（hint 指明改写 NCL） |
| 动态 shape | `E_DYNAMIC_SHAPE`/`E_GRAPH` | importer/shape 推理（静态 shape 门禁） |
| 非 float 输入（f64 等 staging 不支持） | `E_LOWERING` | lowering staging：`unsupported dtype` |
| scale/B 长度 != C | `E_SHAPE_INFER` | importer：`shape [...] must be [C]` |
| scale/B dtype != 输入 dtype | `E_DTYPE` | importer：`dtype ... must match input dtype` |
| 非常量 scale/B（图输入） | `E_LOWERING` | `_instance_norm_channel_const`：`must be a constant initializer` |
| `epsilon < 0` | `E_ATTR_VALUE` | importer：`epsilon must be >= 0` |
| `epsilon <= 0` 或非有限（rank-3/rank-4 一致） | `E_LOWERING` | lowering：`epsilon=%r must be finite and > 0 for xmnpu_ops.instance_norm_f16` |
| 输出 shape != 输入 shape | `E_SHAPE_INFER` | importer shape 推理（IN 输出=输入 shape） |
| 超限 `N*L*Cp > 512*65535` | `E_LOWERING` | `_lower_instance_norm_ncl1d`：`tensor size ... exceeds the instance_norm dense-cvt dispatch limit` |

## 测试（`tools/test_xmnpu_onnx_instancenorm1d.py`，45/45）

独立 numpy fp32 参考 `_ref_in`（有偏方差，ONNX 公式）+ onnx ReferenceEvaluator 对拍（f16 模型直接跑 ReferenceEvaluator，输出 float16）。容差 atol/rtol `2e-2`（f16 舍入）。固定种子 `20261228`。

**正例**：
- 基本 N=1/C=5（Cp=16 非对齐）/L=3、默认 eps（opset13 无属性→1e-5）：io NCL/NHWC、Cp>C padding、numpy 参考、ReferenceEvaluator。
- N=2/C=8（Cp=16，align16 Cp>C）/L=7、eps=1e-3（opset17）：numpy + ReferenceEvaluator。
- C=16（Cp==C 对齐）/L=3；C=17（Cp=32 非对齐）/L=7、eps=1e-2：numpy + ReferenceEvaluator。
- L 变体 1/3/7/33；epsilon 变体（默认 1e-5 opset13、显式 1e-5 opset17、0.1 opset17、1e-2 opset16）。
- f16 图输入 dtype（x/scale/B 全 FLOAT16）。
- 极端/负值/混合（f16 饱和：±1000、±65000、±1e-3、±1e-6 等），有限元素容差 2.0。
- **rank-3 vs rank-4 `[N,C,1,L]` 物理输出逐位一致**（`np.array_equal`，误差 0.0）。
- 链式：Conv1d→IN→Relu、Conv1d→IN→Add（channel bias `[C,1]`）、Conv1d→IN→BN1d（standalone BN 用 running mean/var）、GAP rank-3 `[N,C,1]`→IN（L=1，操作数接受路径）、IN→IN 链。
- `pack_input`/`unpack_output` roundtrip（字节数、shape/dtype、数值）。

**负例**（fail-closed，见门禁表）：rank-2、rank-5、NLC rank-3 布局、动态 shape、f64 输入、scale 长度错、scale dtype 错（f64）、非常量 scale、epsilon<0、epsilon==0、输出 shape 错、超限张量（C=512/L=65536）。

**最大误差**（vs numpy fp32 参考 cast f16 / vs ReferenceEvaluator）：
- 单算子正例最大 `1.953e-3`（numpy）/ `1.754e-3`（ReferenceEvaluator）。
- 链式：Conv1d→IN→Relu `1.953e-3`、Conv1d→IN→Add `1.953e-3`、Conv1d→IN→BN1d `3.906e-3`。
- **总体最大 `3.906e-3`**（Conv1d→IN→BN1d 链），远小于 `2e-2` 容差。rank-3 vs rank-4 逐位一致（0.0）。

**回归**（不退化）：`test_xmnpu_lowering.py` 311/311、`test_xmnpu_ir.py` 36/36、`test_xmnpu_onnx_conv1d.py` 13/13、`test_xmnpu_onnx_bn1d.py` 41/41。`py_compile` 通过。新测试不依赖缺失 fixture（lowering 回归需 mnist，临时只读链接后删除，未入库）。

## 复现（主机/离线，无设备）

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_instancenorm1d"
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_instancenorm1d.py
tools/mlvenv/bin/python tools/test_xmnpu_onnx_instancenorm1d.py     # 45/45
# 回归（lowering 需临时链接 mnist fixture，用后删除）：
tools/mlvenv/bin/python tools/test_xmnpu_ir.py                       # 36/36
tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv1d.py              # 13/13
tools/mlvenv/bin/python tools/test_xmnpu_onnx_bn1d.py                # 41/41
```

## 限制 / 未做项

- **仅 Stage A 主机 lowering**：未做真机验证（不触设备）；未做 plan/ELF 生成路径的真机执行（本提交只扩展主机 lowering + 主机 interpret 对拍）。
- **scale/B 必须常量**：运行时 1-D scale/bias 图输入不被 P1 lowering staging（与 rank-4 既有约束一致）；非常量 scale/B fail-closed `E_LOWERING`。
- **NLC rank-3 不支持**：1-D IN 只接受 NCL `[N,C,L]`；NLC `[N,L,C]` rank-3 显式拒绝（hint 指明改写 NCL），与 1-D BN/Pool 契约一致。
- **C 无显式上限**：超限守卫是 dense-cvt dispatch 限制 `N*L*Cp > 512*65535`（非 C 上限）；C=512/600 等在大 N*L 下仍受该总量限制约束。
- **epsilon 必须 > 0**：`epsilon==0` 被 lowering 拒绝（`E_LOWERING`），与 rank-4 及 `instance_norm_f16` expand 门禁一致（importer 仅拒 `epsilon<0`）。
- **未做训练/反向**、未做动态 shape、未做多输出；与现有 IN rank-4 支持范围一致。
- 未改主仓/文档同步文件/SDK/guard/preflight/阈值/默认行为/ELF/内核库；未 push。
## Round 103 集成记录（2026-12-28）

- 集成分支/工作树：`flash/integrate-r103`（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r103`），基线 main `6e0a8f5`（Round 102 同步提交，含 Round80–R102）。源分支 `qwen/instancenorm1d @ f9d91de`（基线 `2b59136` = Round 101 校准提交，已在 main；源分支未含 R102）。**仅 cherry-pick 两个源提交** `ca1d7e2`（lowering）与 `f9d91de`（tests+notes）→ worktree 提交 `5d8b0b2`、`c7e027b`；**未带 `2b59136` 基线历史**；自动合并与 R102 动态 Gemm `transA=1` 改动无冲突（R102 lowering 全部内容与行为保留：gemm_transa 63/63、gemm_transa_dynamic 23/23 worst 0.006886）。
- 集成后 diff vs `6e0a8f5` 恰 3 files **+970/-30**（`tools/xmnpu_lowering.py` +172/-30、新建 `tools/test_xmnpu_onnx_instancenorm1d.py` 694 行/45 项、本笔记 104 行新建）；IR registry 87、`LOWERING_OPS` 49 不变；未改 `xmnpu_ir.py`/importer/registry/内核库/ELF/ABI、guard/preflight、阈值、默认行为、模型注册表。上文「不做 README/SDK/docs 同步」为**源提交当时范围**；Round 103 集成轮按项目惯例补齐 README/工具链状态/验收注/同步记录与 SDK 镜像（见 `notes/xmnpu-p3-sdk-sync-20261228-r103.md`）。
- 复用验证（主机/离线，TMPDIR `.tmp_flash_r103`，日志 `.tmp_flash_r103/logs`）：`tools/test_xmnpu_onnx_instancenorm1d.py` **45/45 PASS**（总体最大误差 `3.906e-3`，atol/rtol 2e-2；rank-3 vs rank-4 `[N,C,1,L]` 物理输出逐位一致 0.0；负例全 fail-closed）；全量主机回归 **51 条目（50 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（含 in1d 45、lowering 311、IR 36、passes 35、guard 209、preflight 65、gemm_transa 63、gemm_transa_dynamic 23、compile 32、robustness 40、ops_kernels 8、ULP spawn（ulp_accum/ulp_phase1/ulp_report）等；详见同步记录 §5）。fixtures `models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 仅临时只读 symlink、跑后删除。
- 状态：**P1 主机 lowering 能力，仅主机/离线、未真机验证，不得写 device proven**；验收口径/阈值/guard/模型注册表结论不变。复现命令见上文「复现」节（将工作树路径换为 `flash_integration_r103` 或最终 main 即可）。
