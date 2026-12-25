# xmnpu P1 Relu/Clip layout generalization

## Changes
- `tools/xmnpu_lowering.py`: `_lower_relu` and `_lower_clip` now reuse `_f32_activation_layout` and `_ready_after_f32_activation`, extending support from rank-4 NCHW/rank-2 NC to rank-4 NHWC, rank-3 NLC and rank-2 NC while retaining the f16 `tile_max`/`tile_min` compute chain and TileBackend `relu`/`clip` hooks.
- Clip still zero-copies when both `min` and `max` are `None`; bounds parsing now handles importer-normalized input-form bounds (`has_min`/`has_max`) and shifted max-only inputs.
- `LOWERING_OPS` Relu/Clip strategy text updated with layout and hook coverage.
- Empty tensors are rejected with structured `E_LOWERING`.

## Tests
- `tools/test_xmnpu_lowering.py`: added Relu/Clip layout parity and accuracy tests (NCHW regression, runtime rank-4 NHWC Transpose chain, rank-3 NLC, rank-2 NC), Clip lo/hi/one-sided/no-bounds, input-form bounds, legacy vs TileIR, and empty-tensor rejection. Result: 286 passed, 0 failed.
- `tools/test_xmnpu_tilegen.py`: 190/190 passed.
- Host regression: IR 35/35, lowering 286/0, passes 29/29, compile 0 exit, guard 0, preflight 0, robustness --no-write 0, QA 26/26. Log: `/tmp/free_eval/beam_reluclip/regress.log`.

## Limits
- No device/adb work was performed; host/offline only.
- Relu/Clip remain f16 compute-chain ops; no f32 activation conversion was added.
