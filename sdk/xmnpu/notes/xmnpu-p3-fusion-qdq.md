# P3 fusion: opt-in `qdq_conv` pass

## Purpose

`qdq_conv` is an **opt-in** graph pass (not in `DEFAULT_PASSES`). It rewrites

`QuantizeLinear(x) -> DequantizeLinear(x) -> Conv(f32) -> QuantizeLinear(y) -> DequantizeLinear(y)`

into

`QuantizeLinear(x) -> QLinearConv -> DequantizeLinear(y)`.

The f32 Conv weight is quantized to per-output-channel symmetric int8. This is an
approximation, not a bit-identical rewrite.

## Supported pattern

- `Conv`: domain `ai.onnx`/empty/None, one output, at least 2 inputs.
- Input `x`: f32, NCHW, batch `N == 1`, 4-D.
- Quantization: symmetric zero points (`xzp == 0`, `yzp == 0`), scalar positive finite
  `f32` x/y scales, x quantized type `i8`/`u8`.
- Weight: const f16/f32, shape `(OC, C, KH, KW)`, finite.
- Conv attrs: `group == 1`, `strides == [1, 1]`, `dilations == [1, 1]`,
  symmetric pads (`pads[0]==pads[2]`, `pads[1]==pads[3]`, all `>= 0`),
  `kernel_shape` consistent with weight, `auto_pad` only `NOTSET`/empty/None.
- Bias: optional const f32, size `1` or `OC`, finite.
- Output: f32 `conv_out`, non-const, 4-D, batch `N == 1`, `OC` matches weight.
- Pattern hygiene: no graph input/output aliasing for intermediate buffers; single
  consumers for `qx`, `xdq`, `conv_out`, and `qy`; the five nodes must be distinct.

## Conservative error gate

After computing per-channel int8 weights, the pass computes a worst-case output
error bound from weight quantization plus bias rounding:

`bound[oc] = xs * 127 * sum |w_f32 - qw_int8 * w_scale| + 0.5 * xs * w_scale[oc]`

The rewrite is applied only if `max(bound) <= 0.5 * ys`. This guarantees the
rewritten quantized output differs by at most one quantized output unit from the
reference. Graphs that do not meet the bound are skipped and counted in
`qdq_conv_skipped`.

## Measured error

Independent numpy reference, 2000 random trials (varied C/OC/K, input/weight/output
scales, distributions):

- accepted by gate: 964/2000 (48.2%)
- max quantized-output-unit diff among accepted: 1
- max quantized-output-unit diff among all trials: 4
- worst accepted bound: <= 0.5 output unit

Exact-int8-grid weights (weights/bias chosen as integer multiples of their
quantization steps) give 0 unit diff in the measured cases; float accumulation
can still produce at most 1 unit.

## Failures / skips

The pass skips (without mutating the graph) when any of the above conditions fails,
including nonzero zero points, non-scalar x/y scales, unsupported `auto_pad`,
negative/asymmetric pads, batch != 1, group != 1, nonzero stride/dilation, illegal
weights/bias, non-f32 bias, multi-consumer intermediates, or excessive error bound.

## Lowering

Fused graphs lower with `xmnpu_lowering.lower_graph(..., precision="f32")` to
`quant_u8_f32`, `qconv_i8`, `dequant_u8_f32`.

## Tests

`tools/test_xmnpu_passes.py` now contains:

- `test_qdq_conv_optin_and_rewrite`
- `test_qdq_conv_lowering`
- `test_qdq_conv_numeric_tolerance`
- `test_qdq_conv_skips`
- `test_qdq_conv_gate_skips_random_weights`
- `test_qdq_conv_default_not_enabled`

Run:

`tools/mlvenv/bin/python tools/test_xmnpu_passes.py`

Result (Round 58 integration, host/offline, `TMPDIR=/vol1/1000/DeepSeek 工作区/小米Pad项目/.tmp_r58_ice`): **35/35 PASS**.

Round 58 anti-regression evidence (same host): IR 36/36、lowering 291/291、compile 32/32、guard 209/209、preflight 65/65、runner_preflight 14 PASS、QA 26/26；int8 qdq 6/6、qadd 6/6、qgap 5/5、qmm 5/5、graph_compile 14/14、quant_dd PASS。

## Limitations

- Opt-in only (`qdq_conv` not in `DEFAULT_PASSES`); default pipeline unchanged/closed.
- Matches only the specific QDQ+Conv(f32)+QDQ pattern above; other graphs are skipped (no mutation).
- Weight quantization is lossy / approximate (not bit-identical); rewrite gated by conservative worst-case error bound (`max(bound) <= 0.5*ys`).
- No device/NPU execution was performed; device unverified / no device proven.
- No new ELF/plan; guard/preflight/quantization policy unchanged.
- Bias is converted to int32 accumulator bias; extreme biases are skipped.
PY