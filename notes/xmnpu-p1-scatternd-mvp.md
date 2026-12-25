# P1 ScatterND constant-index MVP (host/offline)

- Date: 2026-12-25
- Branch/worktree: `ice/scatternd-const-mvp` @ `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_scatternd_mvp` (baseline `a660c63`)
- Scope: host-only importer + IR interpret MVP for `ScatterND` (path A / conservative subset per `notes/xmnpu-p1-scatter-survey.md`). No device/NPU, no lowering codegen, no guard/preflight/kernel/ELF/runtime ABI changes.

## Supported MVP

- Op: `ScatterND` only (`ScatterElements` remains `E_UNSUPPORTED_OP`).
- Attributes: `reduction` missing/default or `"none"` only.
- Inputs: exactly 3 (`data`, `indices`, `updates`).
- `indices`: **constant initializer/folded const only**, dtype `int64` (ONNX requirement). Dynamic/runtime indices rejected (`E_SCATTER_DYNAMIC_INDEX`).
- Shapes: all static. `indices.rank >= 1`, `K = indices.shape[-1]`, requires `K == rank(data)` (point write only; no slice write). `updates.shape` must equal `indices.shape[:-1]`. `output.shape == data.shape`.
- Dtypes (MVP): `f32,f16,i32,i64,i16,i8,u8,u16,u32,u64,bool` (data/updates same dtype). Tests cover `f32,f16,i32,u8`.
- Semantics (IR `Graph.interpret`): copy `data`, normalize negative indices per axis (`v += dim` when `v < 0`), bounds-check, reject duplicates under `reduction=none`, then write updates at indexed points (numpy-style point scatter). Cross-checked against `onnx.reference.ReferenceEvaluator` in tests when available.

## Diagnostics (structured XmnpuError, fail-closed)

- `E_SCATTER_DYNAMIC_INDEX`: indices not a constant initializer/folded const.
- `E_DTYPE`: indices not int64; or data/updates dtype mismatch.
- `E_SCATTER_UNSUPPORTED`: data dtype not in MVP set; `K != rank(data)` (slice-write not supported).
- `E_SCATTER_REDUCTION_UNSUPPORTED`: `reduction` other than `none`.
- `E_SHAPE_INFER`: static shape/rank violations (data/indices rank, updates shape mismatch, K<1).
- `E_INDEX_OOB`: index out of bounds after negative normalization (includes row/axis/index/dim).
- `E_SCATTER_DUPLICATE_INDEX`: duplicate normalized index tuple with `reduction=none`.
- Lowering: `E_LOWERING` explicit fail-closed when `ScatterND` reaches plan lowering (`tools/xmnpu_lowering.py`), message states host IR/importer MVP only and no device/kernel/runtime scatter ABI wired.
- `ScatterElements`: still importer `E_UNSUPPORTED_OP` (distinct).

## Implementation

- `tools/xmnpu_onnx_importer.py`: add `_op_ScatterND` handler (const-indices validation/normalization/OOB/duplicate checks, static shape checks, emits IR node with `attrs.reduction="none"`).
- `tools/xmnpu_ir.py`: register `ScatterND` in `EXTRA_OPS`/`OP_CATEGORY` (index); add minimal host `Graph.interpret(feeds)` supporting `ScatterND` (+Identity) for host semantic verification (copy data then point-write updates).
- `tools/xmnpu_lowering.py`: explicit `ScatterND` fail-closed `E_LOWERING` (no silent fallthrough/crash).
- `tools/test_xmnpu_onnx_scatter.py`: new host tests (positive + negative/diagnostic cases, fixed-seed f16 case, ReferenceEvaluator cross-check when available).
- `tools/test_xmnpu_ir.py`: registry coverage updated for new op count (`77`) and asserts `ScatterND` is registered but not lowerable.

## Limits / not implemented

- No plan lowering / no NPU device execution / no scatter runtime ABI / no kernel/ELF.
- No `ScatterElements`, no `Scatter` (opset<11 legacy name not separately handled), no `GatherND`/other index ops beyond existing Gather.
- No dynamic indices, no non-int64 indices, no `reduction=add/mul/max/min`, no `K != rank(data)` slice updates, no non-static shapes.
- Duplicate indices are rejected for `reduction=none` (conservative; ONNX says unspecified) to avoid silent nondeterminism.
- `Graph.interpret` is a minimal host helper for ScatterND/Identity verification, not a full IR interpreter.

## Repro (host-only)

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_scatternd_mvp"
mkdir -p "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_scatter"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_scatter"
export PYTHONPATH=tools

tools/mlvenv/bin/python -m py_compile tools/xmnpu_ir.py tools/xmnpu_onnx_importer.py tools/xmnpu_lowering.py tools/test_xmnpu_onnx_scatter.py
tools/mlvenv/bin/python -u tools/test_xmnpu_onnx_scatter.py
tools/mlvenv/bin/python -u tools/test_xmnpu_ir.py
# related importer sanity (optional):
tools/mlvenv/bin/python -u tools/test_xmnpu_onnx_gather.py
tools/mlvenv/bin/python -u tools/test_xmnpu_onnx_slice.py
tools/mlvenv/bin/python -u tools/test_xmnpu_onnx_gather_k64.py
```
