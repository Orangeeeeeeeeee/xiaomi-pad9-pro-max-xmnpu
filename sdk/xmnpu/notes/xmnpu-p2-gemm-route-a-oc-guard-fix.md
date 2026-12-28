# Q61：Route A stock GEMM OC>64 bundle 几何守卫修复

任务：修复 Route A（f16 conv GEMM）在 stock GEMM 路径下 `OC=align16(N)>64` 时
`check_convsplit_geometry` 报 `E_CONV_GEOMETRY` → `export_runtime_bundle` 抛 `E_BUNDLE`
（CLI exit 2）。仅主机/离线，不触设备、不 push。基线 main `d09e8f1`。

## 根因
Route A GEMM 经 `tools/xmnpu_lowering.py:_lower_gemm` 落为 stock 1×1 conv（f16），全分辨率
输出宽 OW=1（rank-2/batch W=1,KW=1；flatten W=pW,KW=pW）。守卫
`tools/xmnpu_conv_geometry.py:check_convsplit_geometry` 对 f16/i8 且 OC>64 要求全分辨率
OW0%16==0（task-65/67/69），OW=1 被拒 → bundle 导出 E_BUNDLE。普通 Conv 路径有宽度填充
workaround（`_emit_conv_image`/`_conv_width_pad_delta`），GEMM stock 路径没有（Q60 审计）。

## 选择方案
不放宽守卫阈值/几何约束/waiver。新增共享 helper `_emit_gemm_stock_conv`
（`tools/xmnpu_lowering.py:6667`）：OC≤64 或 OW%16==0 → 原样 `_emit_stock_conv`（字节不变）；
OC>64 → 右侧零填充输入宽到 align16(OW)（delta=(-OW)%16），stock conv 跑物理宽，再 copy2d
切回逻辑 OW 列（与 `_emit_conv_image` 同 workaround）。KW=1（及 flatten 列 0）只读真实输入列，
切回输出数值不变。填充几何超 smem 或非方核 → `_NeedConvGen` 回落 `xmnpu_convgen.lower_gemm`。
三个 stock GEMM 调用点统一改走 helper：flatten `:7593`、rank-2 `:7663`、batch `:7889`。

## 修复前后矩阵（bundle 导出，guard preflight）
| M,K,N | OC | 修复前 | 修复后 | 数值 interpret |
|---|---|---|---|---|
| 4,256,128 | 128 | E_BUNDLE(E_CONV_GEOMETRY) | PASS | PASS max_abs≈2e-4 |
| 16,256,128 | 128 | E_BUNDLE | PASS | PASS |
| 8,64,128 | 128 | E_BUNDLE | PASS | PASS |
| 32,128,80 | 80 | E_BUNDLE | PASS | PASS |
| 4,64,32 | 32 | PASS | PASS（W=1 不变） | PASS |
| 8,128,64 | 64 | PASS | PASS（W=1 不变） | PASS |
OC>64 修复后走 stock 宽填充（conv 节点 W=16，conv_width_pad=1），非 convgen/阈值绕过。

## 测试结果（均 host-only，tools/mlvenv/bin/python）
- 新增 `tools/test_xmnpu_gemm_oc_bundle.py`：23/23 PASS（OC≤64 PASS、OC>64 bundle+数值 PASS、
  守卫负例仍拒 unsafe/接受 padded、stock W=16 宽填充路径）。
- 回归：`test_xmnpu_gemm_chunking.py` 67/67；`test_xmnpu_onnx_matmul_rank2_m.py` 24/24；
  `xmnpu_conv_ops.py --check-tpl` 17/17；`test_xmnpu_guard.py` 214/214；
  `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS。
- 附加（batch/flatten 无回归）：matmul_batch 19、matmul_b3 30、matmul_bcast 37、gemm_rank2_m 46。
- 说明：任务列的 `test_xmnpu_conv_geometry.py`/`test_xmnpu_onnx_matmul_rank2_n.py` 不存在；
  几何守卫由 `test_xmnpu_guard.py`(214) 覆盖。

## 限制
- 仅主机仿真（interpret/bundle guard）；W 由 1→16 的 stock 路径需真机验证 tile 正确性
  （task-54/65/67/69 矩阵已覆盖 K=1 宽填充，但 GEMM 具体形状未上真机）。
- 大形状（K 大）填充后 smem 仍可能溢出 → 回落 convgen（行为不变）。
- plan/ELF 尺寸：OC>64 增加 pad_x/convphys scratch 与 W=16 conv，plan 略增；OC≤64 不变。

引用：Q60 审计 `notes/xmnpu-p2-gemm-route-a-shape-matrix.md`（@d787e71，分支
qwen/p2-gemm-route-a-shape-matrix）；守卫 task-54/65/67/69 见 `notes/xmnpu-conv-geometry.md`。