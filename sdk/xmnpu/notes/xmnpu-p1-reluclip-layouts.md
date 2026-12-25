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

## lead 核对 / 集成（Round 50，2026-12-25）

- 分支来源：`free-beam/reluclip-layout` tip `6c6dd21`（含 `d3616c2` + 清理），基线 `900f102`；实现 P1 Relu/Clip 布局 NHWC/NLC/NC、`_lower_relu`/`_lower_clip` 复用布局 helper、Clip 输入式界限、空张量拒绝。
- 集成分支：`free-beam/integrate-reluclip`（基线主仓 HEAD `6188178`，含 Round 49 Neg/Abs），合并时 `tools/xmnpu_lowering.py` 自动合并，`tools/test_xmnpu_lowering.py` 冲突按最小 hunk 合并，同时保留 Neg/Abs 与 Relu/Clip 能力/测试。
- lead 独立核对：branch lowering 286/0、tilegen 190；集成后 lowering **291/0**（280 + 11，未漏/重）。
- 本集成 worktree 宿主全量回归（`/tmp/free_eval/lead_integrate_reluclip/regress.log`）：IR 35/35、lowering 291/291、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26、tilegen 190/190（`OVERALL_RC=0`）。
- 限制：仅主机/离线验证，未触设备/ADB/NPU；Relu/Clip 仍为 f16 计算链；TileIR hook 依赖 stock ELF 资产（通过 symlink 提供，未提交）；未改 guard/preflight 规则或 waiver。
