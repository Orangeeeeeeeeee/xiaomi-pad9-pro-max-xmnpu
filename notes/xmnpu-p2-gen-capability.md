# P2 生成式编译能力清单与缺口（2026-12-22 12:25，kc-elem）

> 目的：给 lead / kc-ir / kc-asm 的 P2 分工与 v1.0 路线图（Gate M2：逐点/归约无需手写，
> GEMM/Transpose/通用 Conv 生成覆盖，性能 ≥ 手写 70–80%）提供一份**可核对的现状表**。
> 只记录已落盘/已验证事实；凡是本地/离线验证与真机验证分开标注。未触设备。
> 相关笔记：`notes/xmnpu-toolchain-status.md` §18/§20、`xmnpu-tileir*.md`、`xmnpu-p2-*.md`。

## 1. 状态图例

- **[真机 PASS]**：有真机单次/多次 bit-exact 或容差内 PASS 记录（持锁、timeout、guard 复核）。
- **[本地 PASS]**：仅本地解释器/结构校验/guard preflight/CPU 对拍通过，尚未真机。
- **[阻断]**：已有失败证据或模板/硬件语义未验证，fail-closed。
- **[缺口]**：尚无生成器/内核/route。

## 2. 分层与入口（当前代码）

| 层 | 文件 | 能力 |
|---|---|---|
| Tile IR | `tools/xmnpu_tileir.py` | `TileFunc` v0/v1/v2/v2b：pointwise/reduce 的表达式、dtype、rowparam、interpret；ELF 生成 `tile_<md5[:12]>.elf` |
| TileIR ops/GC | `tools/xmnpu_tileir_ops.py` + `xmnpu_graph_compiler.py` | 图节点 `tile_pointwise`/`tile_reduce`（v1/v2/v2b），`row_fallback`（per-row 节点+行 subbuf 别名+串行边），宽行 `width>512` 列向多 tile；`interpret` 参考 |
| TileGen（沙箱） | `tools/xmnpu_tilegen.py` | `TileProgram`/`TileBuilder`/`plan_tiling`/`compile_tile_program`（`loops_mode="expand"`）与 `TileBackend.supports/compile`；无 `tile_backend` 接入 lowering |
| LoopGen | `tools/xmnpu_tileir_loopgen.py` | `alu_loop_v1`（P-M1 骨架，真机 PASS）；`tma_loop_v1` 仅离线草稿生成器（P-L2a 真机 FAIL，默认 `E_TMA_LOOP_UNVERIFIED`） |
| 探针 | `tools/xmnpu_p2_rowfallback.py`、`xmnpu_p2_probes.py`、`xmnpu_p2_tmaloop.py`、`xmnpu_p2_tmaloop_device.py` | row-fallback（标量/rowparam）真机 PASS；P-L1 multi-pass FAIL；P-L2a TMA-in-loop FAIL（c 全零） |
| Lowering | `tools/xmnpu_lowering.py` | ONNX IR v2 → xkg plan；f32→f16、广播逐点/Clip/LeakyRelu、Gemm/MatMul→conv、Conv/GAP 融合 |
| ConvGen | `tools/xmnpu_convgen.py` | 通用 f16 conv 生成器（zero-pad/group/dwconv 零权重展开/行块+halo/MatMul-Gemm→1x1 conv/GAP 全窗 conv） |
| Conv 模板 | `tools/xmnpu_conv_ops.py` + `xmnpu_graph_compiler.py` | 17 个 stock conv 模板/配方（`--check-tpl` 17/17 本地）；内核来自 stock ELF/白名单 |
| Stock 内核 | `artifacts/xmnpu/kernels/*.elf`、`xmnpu_kernels_dense.py`、`xmnpu_kernels_elem.py`、`xmnpu_kernels_alu.py` 等 | stock conv、dense_cvt（i8→f32）、elem affine（f32）；23 个 ALU 内核 |
| stock quant | `tools/xmnpu_quant_stock_ops.py` | `stock_quant_f16_i8` / `stock_quant_f32_i8` 等 9 参 per-tensor scale/zp，W≤1024, W*R==len |
| QA/模型 | `artifacts/xmnpu/qa/run_local_tests.py`（26/26 PASS）、`tools/xmnpu_e2e_model.py --dry-run`（15 模型） | 本地回归与 15 模型 plan 生成（无冻结 plan sha 变动） |

## 3. 能力矩阵（按算子）

| 类别 | 覆盖现状 | 证据 | 缺口/限制 |
|---|---|---|---|
| **逐点（Pointwise）** | `tile_pointwise` v1/v2/v2b：in/out dtype f16/f32 并支持输出 u8/i8；expr add/sub/mul/min/max/relu/clamp/neg/abs + f32 常量/params 标量槽 6/7/rowparam；二元输入 A/B；v1 `width≤512` 或宽行 `width≤65535` 列向多 tile；v2b 真机验证 | 真机：v1/v2/v2b 全部 PASS（c01–c28，含 f16→u8/i8、i8 min/max、宽行本地 51/51）；`test_xmnpu_tileir*.py` | 宽行 `width>512` 仅本地 PASS（真机窗口待）；`row_fallback` GC 封装 ELF 真机待 guard2 复核（独立探针 scalar/rowparam 真机 PASS 09:51/09:53）；`tileir_pointwise_v1` 模板不识别 `tile_pointwise` 新 ELF（guard2 §9.27 另列口径） |
| **逐点循环（ALU-only / counted loop）** | `alu_loop_v1`（copyKernel→`aluLoopProbe` 骨架，u64 count@slot4，init/step f32）；GC 未集成 | 真机 PASS：`aluLoopProbe` len=8，out[0..7]=1..8；`loopgen` 离线默认 479 / `--full` 496 检查（含 15 模型） | 仅单节点/VMEM 标量流（v4=v12 逐 lane）；非 TMA 宽行；GC 集成 `loop=` 未接；`length>1024` 不接受（探针范围） |
| **逐点循环（TMA-in-loop）** | `tma_loop_v1` 离线草稿生成器（与冻结 P-L2a 49w/64w ELF、plan 逐字节一致） | 本地默认 479 / `--full` 496 PASS；P-L2a 本地 235 checks；**真机 FAIL**（12:16 c 全零，1.241ms，健康正常） | **[阻断]** P-L2a 失败待离线修复（C 绑定/窗口/advance/TMA store 语义）；`TMA_LOOP_VERIFIED=False`，`supports`/`compile_loop`/`emit_tma_loop` 默认 fail-closed；无 guard 模板 |
| **归约（Reduce）** | `tile_reduce` v1/v2：kind sum/max/min/mean（v2 mean 需 p6=1/denom），f32/f16 in/out，宽度固定 512，每 block 一行，`rows×512=n`；`interpret` | 真机 v0/v1/v2 reduce PASS（23/23）；本地/QA 通过 | 仅 512-lane 行内归约（跨行/全局需调用方拼或原生循环）；输入 f32/f16；无 i8/u8 归约；`row_tiles`/多行不支持；mean 需调用方提供 1/denom |
| **广播/逐点派生** | Graph IR 前端广播逐点（Add/Sub/Mul/Div? 支持的 ONNX 子集）→ TileIR/stock elem 节点；`int8` 残差加+ReLU+requant 路径在 elem ops（待你的 ① 集成） | `tools/xmnpu_elem_ops.py`、`tools/xmnpu_kernels_elem.py`、`tools/xmnpu_quant_stock_ops.py`（离线 44 本地 / 真机 elem 内核 PASS 已归档） | per-channel/两半 scale（stage3 grouped quant）可行方案待评估；i8 残差 bit-exact 需 dense_s8_f32 + elem + stock_quant 组合；broadcast 形状与性能未系统测 |
| **GEMM/MatMul** | 当前经 `xmnpu_lowering.py` 降为 1x1 conv（`Gemm/MatMul→conv` + ConvGen/M1 模板） | 15 模型 dry-run PASS；MLP/小图 M1/M2 通过（历史） | 无通用 TileIR GEMM 内核（无 K-loop/分块/TMA 2D/3D）；1x1 conv 路径受 stock conv 约束（OC≤511、512%OC==0、f16、performance 未达通用 70–80% 目标）；缺 TF32/准确度口径说明；K-loop TMA 待 TMA-in-loop 修复 |
| **Conv/通用 Conv** | Stock conv 模板（`xmnpu_conv_ops.py` 17/17 模板）+ `xmnpu_convgen.py` f16 生成器（padding/group/dwconv 零权重展开/行块 halo/非方核）；M1 15 模型 plan 生成与历史真机记录（见 status §18/§20） | `test_xmnpu_convgen.py`、`test_xmnpu_conv_graph.py`、M1 15 模型（7 stock 模板） | Stock 仅 stride1/dilation1/group1/方核/对称 pad、OC≤511且512%OC==0、f16；stride2/dilation/group/dwconv/ConvTranspose 未生成（raw dwconv 探针进行）；非方核/非对称 pad 生成器支持但性能未达 70–80%；f32/f16 精度口径；输入 layout NHWC |
| **Transpose/Layout** | `layout_ops`（task-41）：NHWC 通道 pad/slice、Concat/Split、Transpose、zero Pad 等，由 GC `LO.expand_ir` 展开为 copy2d/gather/phase 原语 | `tools/xmnpu_layout_ops.py`、`test_xmnpu_layout_ops.py`、QA 26/26 | 性能未达 70–80%；大 transpose 需多节点/分段；TileIR 无原生 transpose kernel；通用布局转换与 NCHW 支持范围受 ONNX 子集限制 |
| **Pooling/GAP** | GAP 走 convgen 全窗 conv；MaxPool/AveragePool 视前端支持（lowering 中部分） | lowering/convgen 测试 | 非全局 pooling（池化窗 stride/pad）无专用生成内核；DWConv/Pool 的 stride2 缺 |
| **量化/反量化** | stock quant 节点（f32/f16→i8/u8/i16/u16，per-tensor 9 参，W≤1024, W*R==len、R 需分段）；dense_cvt i8→f32；v2b f16→u8/i8 输出；elem f32 仿射 | `xmnpu_quant_stock_ops.py`、`xmnpu_dense.py`、`xmnpu_graph_compiler.py` stock 节点；本机 bit-exact 对拍 | per-channel/per-两半 scale 需组合方案（scale 缓冲 + 逐元素乘 + stock quant 或自研内核）；i8 残差 bit-exact 组合待落地；无原生 f32→u8/i8 宽行输出（需 W≤512 分块 node） |
| **控制流/循环 DSL** | `xmnpu_tileir_loop.py`（kc-ir task-90 接口：解析 tma_loop_v1、canonical key、fail-closed）；`loopgen` 生成器 | 本地 479 + kc-ir interop PASS | 档 B TMA-in-loop 未验证；predication/尾块、多行 `rows_per_block`、unroll 未实现；只有 ABI/contract 草案 |

## 4. 路线对比与正式结论（给 v1.0 选型）

1. **逐点**：成熟主力是 `tile_pointwise` v1/v2/v2b + `row_fallback`（per-row 节点+别名，已真机 PASS 独立探针，GC 待复核）；宽行 `width>512` 目前仅本地验证（多 tile 别名方案），真机窗口待排。`alu_loop_v1` 已真机 PASS 只覆盖 ALU-only 标量流（可做归约折叠/多元素/融合 epilogue 的起点），但不能替代 TMA 宽行多行。
2. **归约**：128/512 lane 行内归约已覆盖；全局/跨行 reduce 与 mean 需外部拼装；i8 归约缺口。
3. **GEMM**：目前只能用 1x1 conv（受 stock 约束）；要满足 Gate M2 需生成式 GEMM（TMA K-loop/分块）——依赖 TMA-in-loop 修复或独立 2D/3D TMA 描述符探针；当前 P-L2a 失败说明 TMA-in-loop 还不能作为 K-loop 基座。
4. **Transpose**：layout 原语覆盖功能，性能与 TileIR 原生化是缺口。
5. **Conv**：convgen 已覆盖 f16 通用卷积/分组/深度/全窗 GAP；stride2/dilation/ConvTranspose/非对称边界与性能是缺口；stock conv 限制明确。
6. **下一优先级建议**：① 完成 row_fallback GC 集成闭环（真机窗口+guard2 新 SHA 复核）→ 替代多行/多 tile 需求；② 独立 2D/3D TMA/窗口布局探针（不依赖 P-L2a）确认 C 描述符全貌；③ 生成式 GEMM/Conv 性能路线与 M2 缺口表对齐；④ Elem/quant per-channel 方案（i8 残差 bit-exact 组合）与 stage3 联调。

## 5. 参考与复现命令

```bash
tools/mlvenv/bin/python tools/test_xmnpu_tileir.py
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py
tools/mlvenv/bin/python tools/test_xmnpu_tileir_rowfallback.py
tools/mlvenv/bin/python tools/test_xmnpu_tileir_loopgen.py            # 默认 479；--full 496
tools/mlvenv/bin/python tools/test_xmnpu_p2_probes.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop.py
tools/mlvenv/bin/python tools/test_xmnpu_tilegen.py
tools/mlvenv/bin/python tools/test_xmnpu_tileir_loop.py
tools/mlvenv/bin/python tools/test_xmnpu_convgen.py
tools/mlvenv/bin/python tools/xmnpu_conv_ops.py --check-tpl          # 17/17
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py          # 26/26
tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --dry-run --models ...  # 15 模型 plan
```
（具体数字以本文件写毕时各测试输出为准；只读核对见本次会话 12:23–12:25 的测试日志。）
