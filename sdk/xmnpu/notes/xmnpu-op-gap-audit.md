# xmnpu 18 模型算子缺口审计（P1 / task-52）

日期：2026-12-21。审计脚本只读 `models/prepared/*.onnx` 与 `models/golden/*.npz`，结果写本笔记。
基线（task-38 完成时）：`tools/xmnpu_lowering.py` 支持 23 op；5 模型 local 通过；14/18 模型可导入 IR v2。
本审计为 task-52（kc-p1-ops2）第一批实现顺序与内核需求的依据；不触设备。

> 2026-12-24 更新：`tinyyolov3` 的 `Loop` 带 `body` GraphProto 时，importer 现在
> 先判不支持算子再解码属性，报清晰 `E_UNSUPPORTED_OP`（附 node/op 与非目标 hint），
> 不再误报 `E_ATTR_VALUE`；见本文 §7.6 与 `notes/xmnpu-toolchain-status.md` §55。

## 1. 总表（18 个 prepared 模型）

| # | 模型 | adbx | opset | import IR | lowering | 缺口 / 备注 |
|---|------|------|-------|-----------|----------|-------------|
| 1 | mnist | 11 | 13 | OK | **OK / local PASS** | — |
| 2 | super_resolution | 10 | 13 | OK | **OK / local PASS** | pixel shuffle 3× |
| 3 | mobilenetv2 | 100 | 13 | OK | **OK / local PASS**（声明容差 atol .05/rtol .02） | 见 notes/xmnpu-mbv2-head-prestudy.md |
| 4 | resnet18_v2 | 69 | 13 | OK | **OK / local PASS** | — |
| 5 | squeezenet11 | 66 | 13 | OK | **OK / local PASS** | — |
| 6 | tinyyolov2 | 33 | 13 | OK | **OK / local PASS** | local maxabs .0167, fails 0/21125 |
| 7 | densenet121 | 668 | 13 | OK | **OK**（local 精度未过：fails 70/1000 maxabs .0715） | 深层 f16 误差，非 op 缺口；后续单查 |
| 8 | candy | 64 | 13 | OK | FAIL | Pad(reflect)15→16、InstanceNorm15、Resize(nearest)2、Conv2(9×9/3×3 s2) 等 |
| 9 | efficientnet_lite4 | 188 | 13 | OK | FAIL | 输入 **NHWC [1,224,224,3]**、stem Transpose[0,3,1,2]、Softmax1、Clip(relu6)61、Squeeze1、depthwise conv 等 |
| 10 | emotion_ferplus | 52 | 13 | OK | FAIL | Reshape(常量 Parameter1367 [256,4,4,1024])；Div1(常量除数) |
| 11 | googlenet | 143 | 13 | OK | FAIL | LRN2、Softmax1、Gemm transB1、MaxPool13、AvgPool1、Concat9、Permute 等 |
| 12 | inceptionv1 | 143 | 13 | OK | FAIL | LRN2、Softmax1、Gemm transB1、AvgPool pads[0,0,1,1]、Concat 等 |
| 13 | shufflenetv2 | 229 | 13 | OK | FAIL | Transpose 5D [0,2,1,3,4]×16、Split axis1×13、ReduceMean[2,3]×1、Gemm transB1、MaxPool、grouped conv |
| 14 | ultraface_rfb320 | 165 | 13 | OK | FAIL | Transpose [0,2,3,1]×8、Reshape×9、Flatten、Concat(axis0/1/2 含 rank3 axis1)、Slice×6、Gather×8、Div/Exp/Softmax、双输出 [1,4420,2/4] |
| 15 | mobilenetv2_int8 | 100 | 13+com.microsoft | FAIL import | — | 自定义域 QLinearAdd/QLinearGlobalAveragePool；int8 路线 |
| 16 | shufflenetv2_int8 | 229 | 13+com.microsoft | FAIL import | — | MaxPool u8 输入 E_DTYPE；importer Q/DQ 域；int8 路线 |
| 17 | tinyyolov3 | 33 | 13 | FAIL import | — | Loop/控制流（E_ATTR_VALUE body）；v1 非目标，改清晰诊断 |

## 2. 逐模型缺口明细

### candy（mosaic，风格迁移）
- IR 仅 6 类 op：`Add 5, InstanceNorm 15, Pad 16, Relu 10, Conv 16, Resize 2`（Shape 计算链已被折叠）。
- `Pad`：mode=reflect，pads 形态 4 边（值 1 与 4），1 维 pads 常量（f32）；首个 Pad 输入 `[1,3,224,224] → [1,3,232,232]`（pad=4）；conv 自身 pad=0。
- `InstanceNormalization`（opset 13 语义 epsilon=1e-5）：scale/B 各 1D `[C]` 常量，15 个（C=32/64/128…）。
- `Resize`：2 个，nearest + coordinate_transformation_mode=asymmetric + nearest_mode=floor，`sizes` 或 `scales` 常量；典型 56→112（2×）与 28→56。
- `Conv`：正常 3×3 以及 2 个 9×9、2 个 3×3 stride2；opset13 属性 pads/strides/dilations/group。
- 无 Transpose（风格迁移由 Resize+Conv 完成）。

### efficientnet_lite4
- 输入 `images:0` 逻辑 shape `[1,224,224,3]`（**NHWC 语义**）；首节点 `Transpose perm=[0,3,1,2]` 转 NCHW `[1,3,224,224]`。host 必须知道该输入布局为 NHWC（golden `data_0` 也按 `[1,224,224,3]` NHWC 存）；输出 `Softmax:0 [1,1000]`。
- 缺 lowering 支持：通用 Transpose 跟踪/NHWC 输入、Softmax(axis=-1)、Squeeze(axes 常量 [2,3]、on `[1,1280,1,1]`→`[1,1280]`)、Clip(relu6, 61)、depthwise/grouped 3×3/5×5 + 1×1 Conv（53 个 1×1；group 672/960/1632 等）、AveragePool 7×7 s1（global）、Add/BiasAdd、MatMul、BN 7。
- 建议：io_layout 支持 `logical_layout="NHWC"`（或 lowering 根据输入 shape 与首 Transpose 推断并在报告中声明）；其余 op 多数已有，主要新增 Softmax/Squeeze/NHWC 输入/深度可分离 5×5 通用化。

### emotion_ferplus
- 输入 `Input3 [1,1,64,64]`，输出 `Plus692_Output_0 [1,8]`。
- `Reshape Times622_reshape1`：initializer `Parameter1367 [256,4,4,1024]`（4,194,304 elems，f32）→ `[4096,1024]`；常量大张量 reshape 未折叠/或 lowering 直接把 reshape 当激活处理。应支持“权重 reshape 视图”而不复制。
- `Div`：`[1,1,64,64]`（Sub 后）÷ 常量标量/向量（Constant343）→ 可折为乘倒数（广播标量 tile_mul_bcast_f16），或支持 tile_div_bcast_f16。
- 其余 Add13/Conv10/Dropout6/MaxPool4/Relu12/Sub1/MatMul3 多为已有。

### googlenet / inceptionv1
- 二者共享：`LRN 2`（size=5, alpha=0.0001, beta=0.75, bias=1.0）、`Softmax 1`（axis=-1）、`Gemm 1`（transB=1）、`MaxPool 13`（9× 3×3 s1 pads[1,1,1,1]；4× 3×3 s2 pads 0 或 [0,0,2,2]）、`Concat 9`（axis=1）、`Reshape 1–2`、`Dropout 1`、`Relu 57`、`Conv 57`（1×1:37, 3×3:10, 5×5:9, 7×7 s2 pad3:1）。
- googlenet：AveragePool 7×7 s1 pads[0,0,0,0]。
- inceptionv1：AveragePool 7×7 s1 **pads[0,0,1,1]**（非对称 pad；需 AvgPool pad/count_include_pad=0 或 pad+正确除数）；MaxPool s2 pads 有 [0,0,2,2]、[0,0,0,0] 等。
- LRN 需新内核（或由平方/滑窗和/幂次组合，先建议专内核）。

### shufflenetv2
- `Transpose 16`：**5D** perm `[0,2,1,3,4]`（channel shuffle：Reshape→Transpose→Reshape 链）。
- `Split 13`：axis=1，等分 2 输出（2×`[1,58,28,28]` 等）→ 通道维切分（kc-elem layout_split 或 copy2d 行内切片均可）。
- `ReduceMean 1`：axes=[2,3], keepdims=0（[1,464,7,7]→[1,464]? 具体 rank 待确认）。
- `Gemm 1` transB=1；`Gemm` 已有 dense 路径但需确认 transB=1/大 N 分块；`Conv 56`（1×1:36、depthwise 3×3 s1/s2、**grouped conv** group∈{58,116,232}）；`MaxPool 1`（3×3 s2 pad1）；`Concat 16` axis=1；`Reshape 32`；`BN 56`。

### ultraface_rfb320
- 输入 `[1,3,240,320]` NCHW；两输出 `scores [1,4420,2]`、`boxes [1,4420,4]`（rank3）。
- `Transpose 8`：perm `[0,2,3,1]`，把 NCHW 特征转 NHWC 后在通道维做 Concat/Reshape（例：`[1,6,30,40]`→`[1,30,40,6]`→Reshape `[1,3600,2]`；`[1,12,30,40]`→`[1,30,40,12]`→`[1,3600,4]`；`[1,4,15,20]`→`[1,15,20,4]`→`[1,600,2]`；`[1,8,15,20]`→…；`[1,4,8,10]`→`[1,8,10,4]`→`[1,160,2]`；`[1,8,8,10]`→…；`[1,6,4,5]`→`[1,4,5,6]`→ …）。
- `Reshape 9`、`Flatten 1`（axis=2 等）、`Concat 13`（axis=0/1/2，含 rank3 axis=1 拼接为 `[1,4420,2]` / `[1,4420,4]`）、`Slice 6`（axis=2 切片 boxes 坐标等）、`Gather 8`（形状计算链，若折叠则消失）、`Div 2`、`Exp 1`、`Softmax 1`（axis=-1 on scores）、`Relu 37`、`BN 35`、`Conv 52`（含 grouped/depthwise stride2、1×1）。
- 布局设计关键：rank4 NCHW 的 `Transpose [0,2,3,1]` 后逻辑 `[N,H,W,C]` 恰为内部 NHWC 物理布局（无需拷贝）；随后 rank3 `[N,L,C]` 物理即逻辑（channel-last），`Concat axis=1` 为行块拼接（copy2d 可做），`Reshape` 为连续视图。需 lowering 布局跟踪支持 4D→NHWC→view→3D。

## 3. importer / int8 / 控制流缺口

- **com.microsoft 域**（mobilenetv2_int8 / shufflenetv2_int8）：`QLinearConv`(x52/56)、`QLinearAdd`、`QLinearGlobalAveragePool`、`QLinearMatMul`、`DequantizeLinear`、`QuantizeLinear`、`Concat`、`Split`、`MaxPool`、`ReduceMean`、`Transpose`（u8/i8）；当前 importer 拒绝自定义域（E_UNSUPPORTED_OP）。需要：
  1) importer 放行 u8/i8 dtype 及上述 op/shape 推导；验证 prepared 模型实际 op 集合后再定支持表。
  2) int8 路线：QDQ 图折叠/重量化、QLinearConv（u8×i8→i32→u8/i8，scale/zp）、QLinearAdd/MatMul/GAP、u8 MaxPool/Split/ReduceMean/Transpose；需新内核/GC 支持。属单独阶段，不与 f16 op 批混做。
- **tinyyolov3**：`Loop 4`（body 子图）+ `NonMaxSuppression`（控制流/检测后处理）为 v1 非目标；当前 importer 在 Loop body 属性处报 `E_ATTR_VALUE`，应改成清晰的 `E_UNSUPPORTED_OP`（控制流不在 v1 范围），并保持其他 op 解析能力（Cast/Slice/Div/Exp/Sigmoid/Ceil/Round/ReduceMin/Tile/Resize/Concat5D/Transpose/Reshape/Squeeze/Unsqueeze/LeakyRelu/MaxPool auto_pad SAME_UPPER 等）。
- 通用 importer 缺口补充：
  - 常量折叠：大常量 Reshape（emotion）、Shape→Gather→Concat 链（ultraface，若未全折）→ 仅折 shape 计算部分，不折叠大权重本身（或支持 reshape view）。
  - Pad/Resize 的 pads/sizes/scales 输入常量应能读取（importer 已读 initializer，lowering 需支持）。
  - NHWC 输入布局元数据（efficientnet）需从模型输入 shape/首 Transpose 或 manifest 得到，并写入 io_layout/report。

## 4. 实现批次与顺序（task-52 计划）

**B0 基础/布局框架（我自己 + kc-elem 接口）**
- lowering 布局状态扩展：每个 value 记录 logical shape + physical layout（channel-last NHWC 用于 rank4；rank3 `[N,L,C]` 直接连续；rank2 `[N,C]`），支持：
  - 图输入 NHWC（`[N,H,W,C]` 作为 NHWC logical；首 Transpose [0,3,1,2] → identity）；
  - 通用 Transpose perm（4D NCHW↔NHWC 由布局跟踪消去；rank5 [0,2,1,3,4] 与任意 perm 调 kc-elem `transpose_general` 或 copy2d 分解）；
  - Reshape/Flatten/Squeeze/Unsqueeze 任意 rank（连续视图消去；常量权重 reshape 视图）。
- io_layout：支持 logical_layout="NCHW"（默认）/"NHWC"，rank3 输出 `[N,L,C]`，多输出；host pack/unpack 按声明。
- 验收：efficientnet_lite4 import→lower（至少 stem 到 Conv）、ultraface rank3 输出路径、shufflenetv2 5D transpose。

**B1 布局/结构 op（依赖 kc-elem）**
- Pad（constant 0 已有 zero_pad；补任意 pads 4 边与 reflect 模式）、Concat/Split 任意轴（含 rank3 axis1）、Slice 通用（axis/starts/ends/axes/steps，负索引/负 step 已在 IR/旧前端语义）、Resize/Upsample nearest（asymmetric/floor）、Gather 常量折叠后残余。
- 验收：candy lower（Pad+Resize），shufflenetv2 lower（Transpose5D+Split），ultraface lower（Transpose/Reshape/Concat/Slice）。

**B2 计算 op 新内核（依赖 kc-asm）**
- Softmax(f16, axis=-1)、Reduce(mean/min/max/sum, f16, 任意 axes/keepdims, f32 累加)、Div/Exp 逐点（bcast 标量/向量）、InstanceNorm（f16, eps, per-C scale/bias）、LRN（size/alpha/beta/bias）、AvgPool 非零 pad/count_include_pad=0。
- 验收：googlenet/inceptionv1 lower+local；candy local；shufflenetv2 local；emotion local。
- 精度：f16 累加顺序（reduce/softmax/instance norm）注明参考与容差；densenet121 误差另立调查（可能无需新 op，属数值/BN 折叠问题）。

**B3 int8 路线（另立设计）**
- importer u8/i8 + com.microsoft QLinear*；lowering 混合精度；内核/GC 量化支持；目标 mobilenetv2_int8、shufflenetv2_int8。

**B4 非目标/其它**
- tinyyolov3：控制流/Loop/NMS 清晰诊断（E_UNSUPPORTED_OP 含 node/op/原因）；不实现。
- 其它 IR_OPS 中尚未有模型需求的 op（Expand/Tile/Where/ConstantOfShape/DepthToSpace/SpaceToDepth/Cast fp8 等）按 P1 清单补 importer 推导/折叠与测试。

## 5. 内核/节点接口需求（发 kc-asm / kc-elem 的清单）

建议沿用 GC `{op, in:[...], out, ...}` 节点风格（f16 输入/输出，f16/可选 f32 累加）：
- `reduce_f16`：`op,in,out,mode("mean"|"min"|"max"|"sum"),dims,axes,keepdims,len`（f32 累加；降维轴任意）。
- `softmax_f16`：`op,in,out,axis,len`（f32 exp/sum，axis=-1 优先，支持任意 rank 归一化后 dims）。
- `tile_exp_f16` / `tile_div_bcast_f16`（与 bcast 族一致，标量/向量模式）。
- `pad_reflect_f16`：`in,out,H,W,C,pads=[t,l,b,r]`（NHWC 物理，C 对齐通道；reflect 边界）。若 kc-elem 纳入 layout 族可统一 `layout_pad`。
- `resize_nearest_f16`：`in,out,H,W,C,OH,OW,scale_h,scale_w`（asymmetric/floor；NHWC）。建议 kc-elem 评估 gather/copy 组合 vs 专内核。
- `lrn_f16`：`in,out,H,W,C,size,alpha,beta,bias`。
- `instance_norm_f16`：`in:[x,scale,bias],out,H,W,C,eps`（或由 reduce + 逐通道广播组合）。
- `avgpool_f16` 扩展：非对称 pad + `count_include_pad` 除数策略（inceptionv1 pads[0,0,1,1]）。
- 布局（kc-elem）：`transpose` 任意 perm/rank（含 5D）、`concat`/`split` 任意轴（含 rank3 axis1）、`reshape` 视图、`pad`（zero/reflect）、`resize_nearest` 优先级高。

## 6. 待确认/风险

1. densenet121 local 精度 fails 70/1000（maxabs .0715，f16 深层累积或 BN 折叠差异）——需另查，非 op 缺口。
2. efficientnet_lite4 输入 NHWC 语义与 host 数据布局、golden 的存储布局需 kc-model 确认；io_layout 字段需同步给 kc-model/kc-guard。
3. int8 模型是否列为 v1 Gate M1 必过目标，需 lead 决策；f16 两个 int8 模型不做等价降级（无依据）。
4. 内核接口以 kc-asm/kc-elem 最终实现为准；我这边先按上述起草 lowering 适配，冻结解除后按批提交并逐批回归（QA 26、lowering 55+、compile 17、ir 29、bundle 53）。

## 7. 2026-12-21 18:20 进展与解锁记录（kc-ir）

- 已解锁 local PASS（8/18）：基线 5（mnist/super_resolution/resnet18_v2/mobilenetv2/squeezenet11）+ **tinyyolov2**（0.0167/maxabs 0.015247）、**densenet121**（0.019639，plan 983c945c…）、**emotion_ferplus**（0.001531，plan 542,525B sha d574e385…）。
  - emotion 解锁改动：`_lower_div`（仅常量分母，f16→f32 dense + tile_mul_f32 广播 + dense_f32_f16；rank2/rank4）、const_alias reshape（`_is_const`/`_const_array` 支持递归）、rank-2 Relu/Clip 的 H/W=1 修复。
  - tinyyolov2/densenet121：纯 lowering 参数/BN f32 折叠修复，无新 op。
- 仍缺 op（lowering FAIL）：candy/mosaic（Pad reflect 16 + Resize nearest 2 + InstanceNorm 15）、efficientnet_lite4（Softmax 1；NHWC 输入 + 首 Transpose）、googlenet/inceptionv1（LRN 2 + Softmax 1；inception AvgPool 非对称 pad [0,0,1,1]）、shufflenetv2（Split 13 + ReduceMean 1 + channel shuffle Transpose 5D×16）、ultraface_rfb320（Softmax 1 + Exp 1 + Slice 6；Transpose [0,2,3,1]→NHWC 与 rank3 视图/Concat axis0/1/2）。
- int8：mobilenetv2_int8（com.microsoft QLinear* 11 个）、shufflenetv2_int8（u8 MaxPool 等）按二阶段处理；tinyyolov3 控制流保持清晰 E_UNSUPPORTED 诊断。

### 7.1 shufflenetv2 实现方案（B0/B1 待放行后落地）
- **channel shuffle 模式**：`Reshape[N,C,H,W]→[N,g,m,H,W]`（g=2,m=C/g）→ `Transpose perm=[0,2,1,3,4]` → `Reshape[N,C,H,W]`。物理 NHWC 下等价逐像素通道置换：输出通道 `co` 取输入通道 `cin=(co % g)*m + (co // g)`；输出 padded 通道（C=116→Cp=128）保持 0。实现：每个 co 一个 copy2d（rows=N*H*W=784，copy=1，src_row=Cp，dst_row=Cp_out，src_off=cin，dst_off=co）——116 个 copy2d/次×16。
- **Split**：axis=1 通道等分（`split=[58,58]` 等）；每个输出一份 copy2d（rows=N*H*W，copy=ci，src_row=Cp，dst_row=Cp_i=align(ci)，src_off=累计，dst_off=0）；输出零初始化补 padded 通道。
- **ReduceMean axes=[2,3]**：复用 GAP 视图（`views[out]={"kind":"gap",...}`），keepdims=1→`[N,C,1,1]`，keepdims=0→`[N,C]`；`_ensure_ready` 走 `_materialize_gap`（`gap_f16` 池化内核优先，f32 累加；失败回退 gather+tile_add）。Gemm transB=1 可直接消费该 rank2 视图（`_lower_gemm` 非 flatten 分支 `_ensure_ready(a)` 先物化 GAP）。
- 预计首跑：shufflenetv2 Gemm 1024→1000 走 convgen.lower_gemm 分块；Conv 56 个（含 grouped/depthwise）由 convgen 处理。

### 7.2 下一批（等 lead 放行 + kc-asm 内核）优先级
1. Softmax（googlenet/inceptionv1/efficientnet_lite4/ultraface、shufflenet Gemm 后无 softmax）→ 解锁 efficientnet_lite4（另需 NHWC 输入布局 + Squeeze + 深度可分离 5×5（convgen 应已支持））。
2. Split + ReduceMean + channel shuffle → shufflenetv2。
3. LRN + inception AvgPool pad → googlenet/inceptionv1。
4. Pad reflect + Resize nearest + InstanceNorm → candy/mosaic。
5. ultraface：rank3 输出布局/通用 Transpose [0,2,3,1]、Slice、Exp/Div、rank3 Concat/Softmax、双输出 rank3。

### 7.3 2026-12-21 21:30 B0/B1 落地进展（kc-ir，纯本地）

- **lowering 覆盖 23 → 29 ops**：新增 `Softmax`（rank-2/3 last axis，`xops.softmax_f16`）、`Exp`（`xops.tile_exp_f16` + copy2d）、`ReduceMean`（rank-4 spatial axes [2,3]，keepdims 0/1，`xops.reduce(..., "mean")`）、`Split`（rank-4 axis=1 / rank-3 axis=2 / rank-2 axis=1 的 copy2d；不规则 split 来自 opset13 `split` 输入折叠）、`Slice`（单轴 step=1，rank 2/3/4，axes 0/1/2/3）、`Concat`（rank-4 axis=1、rank-3 axis=1/2、rank-2 axis=1）；`LOWERING_OPS` 同步。
- **B0 布局**：
  - NHWC logical 输入识别（`_init_state`：rank-4 input 被 Transpose perm=[0,3,1,2] 消费，或 Conv 权重 shape[1]==D3 且 D3!=D1）：`ready[in].nhwc=True`，物理 buffer 仍为 `[N,H,W,align(C)]`；`io_layout` input/output 标 `logical_layout="NHWC"`；`pack_input/unpack_output` 对 NHWC 不做 NCHW 转置。
  - Reshape 视图：rank4→rank5（`[N,g,m,H,W]` channel-group split）、rank5→rank4、rank4→rank3/rank2、rank3→rank4。
  - **channel shuffle**：`Reshape[N,g,m,H,W] → Transpose[0,2,1,3,4] → Reshape[N,C,H,W]` 在 `_lower_transpose` 识别 rank-5 view，发出 C 个 copy2d（每输出通道 `co` 读 `cin=(co%g)*m+co//g`，rows=N*H*W，copy=1，src/dst_row=Cp）；padded 通道保持 0。其它 5-D perm 报 `E_LOWERING`。
  - `_finish` 对写输出的最后 copy2d 设置 `out_bytes` 覆盖全物理尺寸（避免短输出 buffer）；stats 新增 `softmax_ops/exp_ops/reduce_ops/split_ops/slice_ops/nhwc_inputs/channel_shuffle`。
- **本地验证**：
  - `shufflenetv2` local e2e PASS：max_abs=0.035399，fail_count 0，tolerance atol/rtol 0.02，guard ok（waived 608），plan_sha `a70bb25c2d6bf4b7`，report `models/reports/m1_shufflenetv2.json`（含 56 Conv 含分组/深度、Split 13、ReduceMean 1、channel shuffle 16）。
  - `ultraface_rfb320` local e2e PASS（plan_sha `1d6f08da…`，rank-3 输出）；`test_xmnpu_lowering.py` **73 passed / 0 failed**（新增 softmax_r2、exp_r2、reduce_mean、split_ch、slice_ch、concat_ch、channel_shuffle、nhwc_input 等 12 项）；`test_xmnpu_compile.py` 17/17、`test_xmnpu_ir.py` 29/29。
  - 已更新 test 中 6 个旧用例：原 `Transpose[0,2,3,1]` rank4 已是支持视图，改用 `Transpose[0,1,3,2]` 作为不支持 op 诊断样例。
- **仍阻塞/未完成**（供 kc-asm / kc-conv / kc-model 分工）：
  - `candy/mosaic`：缺 `Pad` reflect（16）+ `Resize` nearest（2）+ `InstanceNorm`（15）——需 kc-asm 在 `xmnpu_ops` 提供后接入 lowering（Pad 常量 0 / Resize 简单路径可先做）。
  - `efficientnet_lite4`：Conv 5×5 depthwise（convgen 支持度 kc-conv 确认）+ NHWC 输入/Softmax 已就绪；`Squeeze/Reshape` 已覆盖。
  - `googlenet/inceptionv1`：缺 `LRN`（2）+ 非对称 pad AvgPool（[0,0,1,1]）——kc-asm 内核 + lowering；`Softmax` 已就绪。
  - `ultraface` 需复核：本轮仅验证了此前 local PASS 结果；Transpose [0,2,3,1] NHWC、rank3 视图/Concat/Softmax 均已有对应实现，请 kc-model 用新 lowering 重跑确认。
  - `resnet18_v2` 真机新故障：kc-model 21:29 定位到 width_pad 后 `stage3_conv1`（14×14×256 K3 stride1 width_pad→16）仍是首错层（max_abs 0.7766），`stage1/2` ≤1ULP；属 kc-conv/kc-asm 几何/内核排查，非本文件 B1 op 范围，kc-ir 离线可协助对比 plan。

### 7.4 2026-12-21 22:50 更新（kc-ir，离线）

- **Pad / Resize 已接入 lowering**（`tools/xmnpu_lowering.py`；此前 §7.3 的“待接”已部分解除）：
  - `Pad`：rank-4 NCHW；pads 4 值或 8 值（8 值时 batch/channel 必须为 0）；支持 `mode=constant`（仅 `constant_value==0`，用 right/bottom 零 pad 的 copy2d 写入零初始化输出）与 `mode=reflect`（调用 `xmnpu_ops.pad_reflect(self, in_buf, out_buf, N, H, W, Cp, pt, pl, pb, pr, dtype="f16")`）；`edge` / 非零 constant_value / 负 pads 报 `E_LOWERING`；N/C 改变报 `E_SHAPE_INFER`；输入须为 NCHW 逻辑布局（NHWC 输入报 `E_LOWERING`）。stats `pad_ops`。
  - `Resize`：rank-4 NCHW，仅 `mode=nearest` + `coordinate_transformation_mode=asymmetric` + `nearest_mode∈{floor,nearest}`（否则 `E_LOWERING`，half_pixel/linear/cubic 需专用内核）；scales 优先（4 值取 H/W），否则 OH/H、OW/W；调用 `xmnpu_ops.resize_nearest(self, in_buf, out_buf, N, H, W, Cp, OH, OW, scale_h, scale_w, dtype="f16")`；N/C 改变 `E_SHAPE_INFER`；stats `resize_ops`。
  - 本地测试：`tools/test_xmnpu_lowering.py` → **82 passed, 0 failed**（含 Pad constant-0/reflect/diag、Resize nearest accuracy/stats/linear diag 等）。
  - **仍缺**：`candy/mosaic` 还需 `InstanceNorm`（15，待 kc-asm 内核 + lowering），故 candy/mosaic 仍阻塞；efficientnet_lite4 5×5 depthwise 待 kc-conv 确认；googlenet/inceptionv1 还需 LRN/非对称 pad AvgPool；ultraface 待 kc-model 用新 lowering 重跑确认。
- **K=1 width_pad 根因与修复**（kc-conv2 22:30 定位）：resnet18_v2 真机 dump C 首坏 `stage2_conv2`（1×1 s2 C64→OC128，56×56→28×28）破坏上游；K=1 之前未纳入 width_pad（`convgen._plan_conv_geometry` 有 `K>1` 门控；lowering `_conv_width_pad_delta` 返回 0）。kc-conv2 已去掉门控并允许 `KH==KW>=1`；新 resnet plan sha `11c443dc4faa4e7e68112c2337de96161c19a647b16bb7f03b423046fcd298cf`，local PASS（max_abs 0.0148277, fail 0, guard 0 err/608 waived）。squeeze 新 plan `a4a3fd39bcae41bf…`。
- **数学等价离线核对（kc-ir）**：整数 f16 输入下新/旧 K1 s2 convgen 路径 **逐位相等**（stage2/3 形状）；随机输入 old-vs-new max 6.1e-5/2.44e-4（1 ULP，BLAS 累加顺序），非移位非数学错误；合成 K1 s2 56→28 C64 OC128 max_abs 0.00046、28→14 C128 OC256 0.00058（vs f64 ref）。Conv+BN 融合已核实（local `v_stage2_conv0_fwd` vs BN1(ort conv0) 0.00246；`v_stage2_conv3_fwd` vs BN3(ort conv3) 0.00357）。
- **全量 K1 非对齐扫描**：10 个 prepared 模型共 100 层（resnet18_v2 2 层 s2；densenet121 20、efficientnet_lite4 16、googlenet 9、inceptionv1 9、mobilenetv2 10、shufflenetv2 10、squeezenet11 8、tinyyolov3 1、ultraface_rfb320 15 均为 s1）；tinyyolov2 无。s1 走 lowering stock width_pad 路径，s2 走 convgen width_pad 路径；旧未 pad plan 需重编后真机复测。
- **待 kc-guard 更新**：`tools/xmnpu_conv_geometry.py:211` 仍把 `KH==1` 无条件判 safe（K1 非对齐 OW 已证伪），已消息 kc-guard 改为通用规则。

### 7.5 2026-12-22 01:35 状态更新（kc-ir，纯本地）

- **B1/B2/B3 解锁**：
  - `googlenet`：`--local-only` **PASS**（plan `efade609…`，5283 nodes，max_abs 0.0004986 / max_ulp 6 / fail 0，guard 0/698 waived；主报告 01:23 刷新为 local pass，待真机）。
  - `inceptionv1`：`_lower_pool` 非对称 pad + `count_include_pad=0`（AvgPool 7×7 pads=[0,0,1,1]，inception AvgPool_138）已落盘并本地 e2e **PASS**（plan sha256 `04536e38079d0158`，max_abs 0.00021956861，max_ulp 5，fail 0，guard 0 error/0 warning/720 waived，local_interpret_ms 1275.657；`test_xmnpu_lowering.py` 加 `avgpool_pad_cip0/cip1` 两项）。
  - `candy` / `mosaic`：InstanceNorm（15）+ Pad reflect（16）+ Resize nearest（2）已在 lowering 落盘；kc-conv2 `_row_split_conv` 行带 halo（`rows_out+KH-1`）修复后 local **PASS**（报告 00:28，容差按 lead 批准的 f16 累加超控；不再 E_LOCAL_MISMATCH）。
- **gather K 上限修复**：`tools/xmnpu_lowering.py` `_POOL_GATHER_K_MAX` 112→64（stock `gatherHalfTmaSt` 功能硬上限 K≤64，K=65 FAIL；见 `notes/xmnpu-lowering.md` §12）；tinyyolov2 新 plan `ba3db60e8170eb07` local PASS（12,250 nodes / 10,753 bufs / 5 段，gather K>64=0，max_abs 0.0166903，guard 0 error/476 waived）；旧真机失败 plan `25dc00342b1e…` 为 K=112 挂起根因（StreamSync=10/rc=8）；残余风险为 layer1 conv `W=416/smem=520,704` 未验证。
- **仍 blocked/非 v1**：`efficientnet_lite4`（depthwise 3×3/5×5 stride2 大 group Conv，convgen group 原型 kc-conv2 本地验证过 30 个 depthwise 中 17 个 p7>0x80000 需 16 通道分块；尚未落盘合并）；`mobilenetv2_int8`（QLinearAdd 不支持）、`shufflenetv2_int8`（u8 MaxPool）为 P1 量化遗留；`tinyyolov3`（Loop/NonMaxSuppression，v1 非目标诊断）；`googlenet`/`inceptionv1` 已 local PASS 待真机。

## 7.6 2026-12-24 03:38 控制流诊断更新（tinyyolov3）

- `models/prepared/tinyyolov3.onnx` 的 `TFNodes/yolo_evaluation_layer_1/arange__173_loop`（op=`Loop`）
  带 `body` 子图属性；旧顺序先 `_decode_attrs` 报 `E_ATTR_VALUE`（"subgraph attribute 'body' ... not
  supported in v1"），掩盖了“控制流算子是 v1 非目标”的真实原因。
- `tools/xmnpu_onnx_importer.py` 现把不支持算子的 handler 检查前置到属性解码之前：控制流节点
  报 `[E_UNSUPPORTED_OP] node=... op=Loop`，hint 为
  `control-flow ops (If/Loop/Scan) are outside v1 scope; unroll the loop at export time`；
  受支持算子的属性校验（含 `E_ATTR_VALUE`）不变。
- 回归：`tools/test_xmnpu_ir.py` 新增带真实 `body` GraphProto 的 `Loop` 用例，`test_real_models_prepared`
  的 `tinyyolov3` 预期码更新为 `E_UNSUPPORTED_OP`；DIAG harness 34/34 通过；`xmnpu_compile` 文本与
  `--json` 诊断均为上述清晰错误（无崩溃/无 E_ATTR_VALUE）。`tinyyolov3` 仍为 v1 非目标，不实现控制流。
