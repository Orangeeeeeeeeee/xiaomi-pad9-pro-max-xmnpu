# P1 ConvTranspose 一般 stride / output_padding 主机 lowering

## 改动

- `tools/xmnpu_lowering.py`：ConvTranspose 不再只接受 `stride=(1,1)`、`output_padding=(0,0)`。
  - 校验 stride 为两个 >=1 整数；校验 `0 <= output_padding[i] < max(stride,dilation)`。
  - 等效 Conv padding 计算加入 output_padding：`equiv_bottom/right += output_padding`。
  - strided transpose 通过在输入行列间插入 `stride-1` 个零（先垂直、再水平）生成上采样输入，再按 stride=1 的等效 Conv 执行；权重翻转/分组映射不变。
  - `LOWERING_OPS` 与 hint 文案更新为 general stride/output_padding。
- `tools/test_xmnpu_convtranspose.py`：新增 stride=2、stride=3、非零 output_padding、组合 dilation/group 测试，以及 ONNX 合法但 ORT 1.32 runtime 拒绝的 `stride=(1,1), dilation=(2,1), output_padding=(1,0)` 用例（NumPy 参考）；诊断改为无效 stride/output_padding 的直接 IR 用例；当前 32/32 PASS。

## 数学

ONNX ConvTranspose 输出尺寸：
`OH = (H-1)*sh + oph + dh*(KH-1) + 1 - pt - pb`。

上采样输入 `H'=(H-1)*sh+1` 后，等效 stride=1 Conv 输出：
`OH = H' + (effK-1-pt) + (effK-1-pb+oph) - effK + 1`
`= (H-1)*sh + effK - pt - pb + oph`，与 ONNX 一致。列方向同理。

## 验证

- `tools/test_xmnpu_convtranspose.py`：32/32 PASS
- `tools/test_xmnpu_lowering.py`：280/0 PASS
- `tools/test_xmnpu_ir.py`：35/35 PASS
- `tools/test_xmnpu_tilegen.py`：190 checks PASS
- `tools/test_xmnpu_passes.py`：29/29 PASS
- `tools/test_xmnpu_compile.py`：32/0 PASS
- `tools/test_xmnpu_guard.py`：0 failures
- `tools/test_xmnpu_preflight.py`：OK
- `tools/test_xmnpu_robustness.py --no-write`：40/40 PASS
- `artifacts/xmnpu/qa/run_local_tests.py`：26/26 PASS

## ONNX spec vs ORT 1.32

- 本实现保持 ONNX 上界：`0 <= output_padding[i] < max(stride[i], dilation[i])`。
- ONNX 1.24 schema 与 ORT `conv_transpose_attributes.h` 明确按 `max(stride,dilation)` 校验。
- ORT 1.32 在 `output_padding >= stride` 且 `dilation > stride` 时可能额外拒绝，这是 Col2Im 一致性检查，不是 ONNX 非法条件；本仓库用例 `ct_outpad_dil_stride1` 故意覆盖该差异并使用 NumPy 参考，而非 ORT runtime。

## 内存风险（P2）

- strided transpose 通过物化上采样激活：`Hs=(H-1)*sh+1`、`Ws=(W-1)*sw+1`，实际分配约 `2*Hs*W*Cp` 与 `2*Hs*Ws*Cp` bytes。
- 当前无额外内存上限；大 stride 或大特征图可能耗尽内存/TMA 限制。P2 再考虑 cap/分块。

## 复核结论与 lead 决策

- 独立复核整体通过（ORT 33/33、convtranspose 30/30、lowering 280、QA 26/26）。
- lead 核实 output_padding 上界应按 ONNX `max(stride,dilation)`，不改代码。
- 本分支仅主机/离线验证，未触设备/adb/su/NPU。

## 限制

- 仍仅 rank-4 NCHW、N=1、常量权重/偏置；rank-3/5、N>1、动态权重继续拒绝。
- ONNX auto_pad 仍由 importer 解析；直接 IR 要求 auto_pad=NOTSET。
- 等效 Conv pads 任一侧 <0 仍拒绝，不静默截断。
- 主机 f16 对照容差沿用 2e-2；未做真机验证。
