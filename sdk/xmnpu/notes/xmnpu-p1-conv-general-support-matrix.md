# P1 Conv 通用支持矩阵（离线审计）

> **状态与口径（Round 59 集成，2026-12-25）**：仅主机/离线审计与主机测试；**未新增 Conv 生产 lowering 代码**
> （未修改 `_conv_weights` / `_lower_conv` 主逻辑，未改 guard/阈值）；未触设备/ADB/NPU，**未生成或验证 device ELF**，
> 不得写 device proven。

工作树：`/tmp/free_eval/beam_conv_general`，分支 `free-beam/conv-general`，HEAD `1ce40c8`。仅主机/离线；未触设备。

## 1. 导入器（`tools/xmnpu_onnx_importer.py`）

- `_conv_geom` L2026-2115：rank 3..5（1D/2D/3D conv），group>=1，strides/dilations>=1，kernel>=1，auto_pad `NOTSET/SAME_UPPER/SAME_LOWER/VALID`，pads 非负，通道整除校验，输出尺寸推导。
- `_op_Conv` L2116-2153：dtype 必须 `FLOAT_DTYPES`（`f32/f16/f64`，`tools/xmnpu_ir.py:90`）；weight dtype 必须与 input 一致；bias 可选，shape `[OC]`；输出 shape `[N,OC,...]`；attrs 规范化为 `strides/dilations/group/kernel_shape/pads`，`auto_pad=NOTSET`。
- `_op_QLinearConv` L2308-2410：输入/权重 `i8/u8`，zero-point/scale 校验，group/strides/dilations/pads 同样支持；bias int32 可选。
- `_op_ConvTranspose` L2154-2307：rank 3..5，strides/dilations/output_padding/pads 校验，group，auto_pad 仅 NOTSET；weight shape `[Cin,OC/group,KH,KW]`。

结论：导入器层对几何（非方核、stride>1、dilation>1、非对称 pad、group、auto_pad SAME/VALID）基本支持；dtype 仅浮点 Conv（QLinearConv 单独 int8 路由）。

## 2. 主机 lowering / interpret（`tools/xmnpu_lowering.py` + `tools/xmnpu_convgen.py`）

- `_conv_weights` L3784-3939：Conv/ConvTranspose rank 必须 4，N 由 `_lower_conv` 限制为 1；group 必须整除 C/OC；weight 常量；bias 可选；支持 pre/post BN fold；ConvTranspose 仅 strides `[1,1]`、output_padding 0、dilation>=1、pads 非负，等价 Conv 转换。
- `_lower_conv` L3941-4110+：仅 rank-4 输出；`N != 1` 拒绝（Conv L3956-3962）；auto_pad 仅 NOTSET/空（L3983-3985）；pads 可 2 或 4（asym 进入 convgen）；stride/dilation 任意正整数；对称 pad 时 stock conv，非对称时 `pad=0` + convgen pads tuple。
- stock 路径 L4006-4060：仅 `SH=SW=DH=DW=1` 且 sym_pad；convgen L4061-4090：支持 stride/dilation/group/non-square kernel/asym pads，但受 geometry guard 与 smem 限制。
- `xmnpu_convgen._plan_conv_geometry` L291-395：支持非方核（KH/KW 独立）、stride/dilation pair、asym pads、group；K=max(kh_eff,kw_eff)，square canonical kernel；dense group expansion；channel pad 到 16；OC pad 规则；width_pad 对齐 16。
- dtype：Lowerer 仅 `precision="f16"`（L260-270）；Conv 强制 f16（L4016-4019）；f32/f64 导入但主机 lowering 不支持。

已验证：
- `test_xmnpu_convgen.py`：43/43 PASS（host interpreter）。
- `test_xmnpu_onnx_conv.py`：9/9 PASS（含 Conv 3x3 C64/OC16，device push 缺失但本地路径通过）。
- `test_xmnpu_lowering.py`：dense conv、depthwise stride2 group3、asym stride2 等样例（L393-418）。

## 3. 设备静态约束（只读）

- `tools/xmnpu_conv_geometry.py` L1-75：stock `convSplitHW` geometry guard；`check_convsplit_geometry` L203+；`SMEM_LIMIT=0x80000` L116。
- guard 集成 `tools/xmnpu_guard.py:11520-11556`：节点 geometry 重建失败或 unsafe -> `E_CONV_GEOMETRY`（hard/non-waivable）。
- 关键规则：C%16==0，OC in {1,2,4,8} 或 OC%16==0，square kernel，stride/dilation/group==1（stock hard constraints，L76-77）；K>=1 且 full-res OW%16!=0 且 OC>64 -> unsafe（L63）；K=1 OC<=64 仍视为安全；width_pad 到 16-aligned 是推荐修复。
- convgen 路径仍需 p5+p6+p7 < 0x80000，且 width_pad 会增加 exec MACs；device 证据覆盖不完整（L169-171）。

## 4. 支持矩阵（能力 x 层）

| 能力 | 导入器 | 主机 lowering/interpret | 设备静态 guard | 结论 |
|---|---|---|---|---|
| f16 Conv | 支持 | 支持（stock/convgen） | 受 geometry guard | 支持 |
| f32/f64 Conv | 支持 | 不支持（precision 仅 f16） | n/a | 导入可，主机不可 |
| 非方核 KH!=KW | 支持 | 支持（convgen square canonical） | stock 仅 square | convgen 路径支持，stock 不 |
| stride>1 | 支持 | 支持（convgen downsample） | stock 仅 stride=1 | convgen 路径支持 |
| dilation>1 | 支持 | 支持（convgen zero-insert taps） | stock 仅 dilation=1 | convgen 路径支持 |
| 非对称 pad | 支持 | 支持（convgen pads tuple） | stock 仅 sym pad | convgen 路径支持 |
| group>1 | 支持 | 支持（dense expansion） | stock 仅 group=1 | convgen 路径支持 |
| auto_pad SAME/VALID | 支持（pads 计算） | 仅 NOTSET（importer 已转 pads） | n/a | 通过 importer 规范化支持 |
| 1D/3D Conv | 支持 | 不支持（仅 rank 4） | n/a | 导入可，主机不可 |
| batch N>1 | 支持 | 不支持（N=1） | n/a | 导入可，主机不可 |
| QLinearConv int8 | 支持 | 路由到 int8 lowering | 待 guard/设备 | 路由存在，本文未深审 |
| ConvTranspose | 支持 | 仅 strides 1, dilation>=1, output_pad 0 | n/a | 限制较多 |

## 5. 缺口优先级

1. P0：f32/f64 Conv 主机 lowering（当前全链路 f16；需明确 v1 是否只承诺 f16）。
2. P0：rank 3/5 与 batch N>1 Conv lowering（或 importer 明确拒绝并诊断）。
3. P1：stock conv geometry guard 与 convgen device 证据缺口（非方核/dilation/group/asym pad 的真机覆盖）。
4. P1：ConvTranspose 支持 strides/output_padding/dilation 扩展。
5. P2：QLinearConv 主机/设备全链路矩阵（本报告未深审 int8 lowering）。

## 6. Phase 2

未做代码改动：当前矩阵中低风险、主机可验证的小增量不明确；避免修改 `_conv_weights`/`_lower_conv` 与 CT 分支冲突。建议下一 increment 为 importer 诊断硬化：对 lowering 不支持的 Conv 几何（rank!=4、N!=1、f32/f64）在导入期或 lowering 期给出稳定 `E_UNSUPPORTED`/`E_LOWERING`，并配单测；或新增 convgen 主机测试覆盖 asym pad + dilation + non-square kernel 组合。

## Phase 2 (2026-12-25)

- 无生产代码改动：未修改 `_conv_weights`/`_lower_conv` 主逻辑；仅新增离线测试与笔记。
- 新增 `tools/test_xmnpu_p1_conv_diagnostics.py`：6/6 PASS，覆盖 rank3/rank5/N=2 Conv 的 `E_LOWERING` 清晰拒绝，以及 f32/f64 precision 的 `E_DTYPE`/direct lowering 诊断。
- 新增 `tools/test_xmnpu_convgen_phase2_combos.py`：1/1 PASS，覆盖 group=2 + non-square kernel + asymmetric pads + dilation + stride 的主机 interpreter 验证。
- 现有测试：`test_xmnpu_convgen.py` 43/43 PASS；`test_xmnpu_p1_lowering_extra.py` 51 passed / 2 failed，失败仅缺 `models/prepared/embedding_lookup.onnx` golden（环境缺失，与本次无关）。
- 限制：f32/f64 Conv 在导入器仍接受 FLOAT_DTYPES，但 P1 主机 lowering 仅 f16 计算；rank3/5 与 N>1 仍不支持。未生成/验证 device ELF，未改 guard 阈值。
