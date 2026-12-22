# xmnpu P3 compile-mode comparison (`xmnpu.p3.compare.v1`)

- generated_at: 2026-12-22T02:55:03Z
- precision: `f16`, default_batch: `1`, tile_backend: `auto`
- device_access: **false** (host-only compile + local interpret)
- modes: `base` (default compile (no optimize / no memplan)), `opt` (optimize=True with DEFAULT_PASSES), `memplan` (memplan=True (liveness arena plan)), `affine` (optimize=True with AFFINE_PASSES (conv_affine opt-in)), `autosplit` (default compile + automatic segmentation (auto-split when plan > limits; runner_args derived for the runner; same compile flags as base))

## Per-model results

| model | mode | status | plan bytes | Δbytes | nodes | Δnodes | bufs | segs | IR nodes | bitwise=base | local golden (fail/max_abs/max_ulp) | compile ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mnist | base | ok | 26354 | - | 49 | - | 63 | 1/single | 11 | - | 0 / 0.005829215049743652 / 10.0 | 650.534 |
| mnist | opt | ok | 26354 | +0 | 49 | +0 | 63 | 1/single | 11 | yes | 0 / 0.005829215049743652 / 10.0 | 10.169 |
| mnist | memplan | ok | 31347 | +4993 | 49 | +0 | 19 | 1/single | 11 | yes | 0 / 0.005829215049743652 / 10.0 | 9.692 |
| mnist | affine | ok | 26182 | -172 | 49 | +0 | 63 | 1/single | 9 | yes | 0 / 0.005829215049743652 / 10.0 | 7.864 |
| mnist | autosplit | ok | 26354 | +0 | 49 | +0 | 63 | 1/single | 11 | yes | 0 / 0.005829215049743652 / 10.0 | 6.223 |
| super_resolution | base | ok | 3240726 | - | 6519 | - | 406 | 3/split | 10 | - | 0 / 0.0019354820251464844 / 6519.0 | 1047.669 |
| super_resolution | opt | ok | 3240726 | +0 | 6519 | +0 | 406 | 3/split | 10 | yes | 0 / 0.0019354820251464844 / 6519.0 | 889.331 |
| super_resolution | memplan | ok | 3243163 | +2437 | 6519 | +0 | 279 | 3/split | 10 | yes | 0 / 0.0019354820251464844 / 6519.0 | 1218.518 |
| super_resolution | affine | ok | 3240726 | +0 | 6519 | +0 | 406 | 3/split | 10 | yes | 0 / 0.0019354820251464844 / 6519.0 | 891.096 |
| super_resolution | autosplit | ok | 3240726 | +0 | 6519 | +0 | 406 | 3/split | 10 | yes | 0 / 0.0019354820251464844 / 6519.0 | 885.717 |
| emotion_ferplus | base | ok | 615429 | - | 937 | - | 376 | 1/single | 52 | - | 0 / 0.001530960202217102 / 41.0 | 546.956 |
| emotion_ferplus | opt | ok | 615429 | +0 | 937 | +0 | 376 | 1/single | 52 | yes | 0 / 0.001530960202217102 / 41.0 | 545.977 |
| emotion_ferplus | memplan | ok | 640296 | +24867 | 937 | +0 | 198 | 1/single | 52 | yes | 0 / 0.001530960202217102 / 41.0 | 798.385 |
| emotion_ferplus | affine | ok | 606415 | -9014 | 937 | +0 | 376 | 1/single | 42 | yes | 0 / 0.001530960202217102 / 41.0 | 622.571 |
| emotion_ferplus | autosplit | ok | 615429 | +0 | 937 | +0 | 376 | 1/single | 52 | yes | 0 / 0.001530960202217102 / 41.0 | 643.226 |
| densenet121 | base | ok | 4357751 | - | 8042 | - | 2435 | 3/split | 668 | - | 0 / 0.021592140197753906 / 11634.0 | 4356.093 |
| densenet121 | opt | ok | 4357751 | +0 | 8042 | +0 | 2435 | 3/split | 668 | yes | 0 / 0.021592140197753906 / 11634.0 | 3944.807 |
| densenet121 | memplan | ok | 4445319 | +87568 | 8042 | +0 | 1400 | 3/split | 668 | yes | 0 / 0.021592140197753906 / 11634.0 | 4967.963 |
| densenet121 | affine | ok | 4361315 | +3564 | 7924 | -118 | 2199 | 3/split | 491 | NO (declared) | 0 / 0.028682589530944824 / 10812.0 | 4156.426 |
| densenet121 | autosplit | ok | 4357751 | +0 | 8042 | +0 | 2435 | 3/split | 668 | yes | 0 / 0.021592140197753906 / 11634.0 | 3864.92 |
| mobilenetv2 | base | ok | 6862858 | - | 11380 | - | 2726 | 4/split | 100 | - | 0 / 0.04232311248779297 / 14718.0 | 2624.584 |
| mobilenetv2 | opt | ok | 6862858 | +0 | 11380 | +0 | 2726 | 4/split | 100 | yes | 0 / 0.04232311248779297 / 14718.0 | 2711.12 |
| mobilenetv2 | memplan | ok | 7074251 | +211393 | 11380 | +0 | 1030 | 4/split | 100 | yes | 0 / 0.04232311248779297 / 14718.0 | 3638.815 |
| mobilenetv2 | affine | ok | 6862858 | +0 | 11380 | +0 | 2726 | 4/split | 100 | yes | 0 / 0.04232311248779297 / 14718.0 | 2755.684 |
| mobilenetv2 | autosplit | ok | 6862858 | +0 | 11380 | +0 | 2726 | 4/split | 100 | yes | 0 / 0.04232311248779297 / 14718.0 | 2882.324 |
| googlenet | base | ok | 3071933 | - | 5283 | - | 2202 | 2/split | 143 | - | 0 / 0.0004986226558685303 / 6.0 | 1537.398 |
| googlenet | opt | ok | 3071933 | +0 | 5283 | +0 | 2202 | 2/split | 143 | yes | 0 / 0.0004986226558685303 / 6.0 | 1493.023 |
| googlenet | memplan | ok | 3236419 | +164486 | 5283 | +0 | 798 | 2/split | 143 | yes | 0 / 0.0004986226558685303 / 6.0 | 1975.627 |
| googlenet | affine | ok | 3071933 | +0 | 5283 | +0 | 2202 | 2/split | 143 | yes | 0 / 0.0004986226558685303 / 6.0 | 1636.098 |
| googlenet | autosplit | ok | 3071933 | +0 | 5283 | +0 | 2202 | 2/split | 143 | yes | 0 / 0.0004986226558685303 / 6.0 | 1703.294 |

## Summary by mode

| mode | ok | error | plan bytes total | nodes total | bitwise=base | local golden ok |
|---|---|---|---|---|---|---|
| base | 6 | 0 | 18175051 | 32210 | - | mnist,super_resolution,emotion_ferplus,densenet121,mobilenetv2,googlenet |
| opt | 6 | 0 | 18175051 | 32210 | 6/6 | mnist,super_resolution,emotion_ferplus,densenet121,mobilenetv2,googlenet |
| memplan | 6 | 0 | 18670795 | 32210 | 6/6 | mnist,super_resolution,emotion_ferplus,densenet121,mobilenetv2,googlenet |
| affine | 6 | 0 | 18169429 | 32092 | 5/6 | mnist,super_resolution,emotion_ferplus,densenet121,mobilenetv2,googlenet |
| autosplit | 6 | 0 | 18175051 | 32210 | 6/6 | mnist,super_resolution,emotion_ferplus,densenet121,mobilenetv2,googlenet |

## Declared non-bitwise modes / autosplit

- `densenet121/affine`: declared non-bitwise (conv_affine folded 59 groups / removed 177 nodes; f16 BN merge performs a single RN-even quantization instead of the original Conv f16 + BN f16 double rounding; IR reference outputs stay equal, local golden within tolerance)

| model | tile_backend | runner_args | segments |
|---|---|---|---|
| mnist | off | - | base:1,opt:1,memplan:1,affine:1,autosplit:1 |
| super_resolution | off | --split-nodes 3000 --no-inspect | base:3,opt:3,memplan:3,affine:3,autosplit:3 |
| emotion_ferplus | off | - | base:1,opt:1,memplan:1,affine:1,autosplit:1 |
| densenet121 | tileir | --split-nodes 3000 --no-inspect | base:3,opt:3,memplan:3,affine:3,autosplit:3 |
| mobilenetv2 | off | --split-nodes 3000 --no-inspect | base:4,opt:4,memplan:4,affine:4,autosplit:4 |
| googlenet | tileir | --split-nodes 3000 --no-inspect | base:2,opt:2,memplan:2,affine:2,autosplit:2 |

Notes: `bitwise=base` prefers compiled-plan execution outputs (`--local-golden` -> `local.outputs_sha256`, golden inputs through GC.interpret) and falls back to `compile_model`'s reference fnv64 digests (`ir_bitwise_equal_to_base` records the fnv64 comparison separately). `local golden` is numpy interpret vs frozen golden (host-only, tolerance policy from `xmnpu_e2e_model.make_tolerance_policy`). `NO (declared)` marks modes whose non-bitwise status is a declared contract (currently `conv_affine` f16 BN folding); `NO (unexpected)` is a regression. `autosplit` records the default automatic segmentation fields (triggered / segment_count / runner_args) for device queues.
