# MobileNetV2（224×224）GAP+分类头路径预研（离线，不改共享文件）

日期：2026-12-21；作者：kc-conv（task-40 后续自选离线预研，未触设备、未改编译器）。
输入证据：`models/reports/m1_mobilenetv2.json`（M1 local-only 报告）与
`/tmp/xmnpu_m1_e2e/mobilenetv2/{plan.xkg,ir_v2.json,report.json}`（kc-model 的 M1 编译产物，
报告生成 2026-12-21T06:04:36Z）。

## 结论（TL;DR）

- kc-ir Lowerer **已走推荐路径**：`GlobalAveragePool '472'` → GAP f32 归约（xmnpu_kernels_pool `gap_f16`
  展开为 gather+add+f32→f16）→ rank-2 物化 `v_472` → `Gemm 'Gemm_104' [1,1280]x[1280,1000]`
  降为 **1×1 conv**（`C_pad=1280, OC_pad=1008`）+ 单独 `tile_add_f16` bias。
- 未使用 `gap_classifier_f16` 全窗融合（正确选择）：7×7/1280→1000 全窗权重 **126,443,520 B**
  （hex 252,887,040 字符）vs 当前 1×1 权重 **2,580,480 B**（48.98× 差距）；全窗执行 MAC
  63,221,760 vs 1×1 1,290,240（49× 差距）。
- 当前整图 `plan.xkg` 1,328,208 B，实际 node 行 **2,554**、buffer 647；`split-nodes` 默认阈值 3000，
  因此 MobileNetV2 **单段即可覆盖全图**（只要其他 staging 正确），无需为分段再拆。
- 主要成本在 GAP 归约展开：`pool596` 相关 **149 个 node 行**（98× gatherFloatTmaSt、48× DemoAddKernel f32、
  1× DenseF16ToF32、1× scaleF32U64、1× DenseF32ToF16），pool 临时 buffer 合计 **3,125,276 B**；
  这是目前为正确性付出的代价，可留待 P2 专用 GAP 内核优化。

## 逐项数据

### 1) Lowering 报告（`checks.compile.lowering`）

| 项 | 值 |
|---|---|
| graph ops | Conv 52, Add 10, Clip 35, GlobalAveragePool 1, Gemm 1, Reshape 1（nodes=100） |
| emitted_nodes (lowering 层) | 599（含 conv_stock 74、conv_row_split 12、conv_convgen 5、gemm_fused_conv 1、pool_node 1、tile_ops 133、copy2d 76、gather_nodes 0） |
| legacy_ops | conv, copy2d, gap_f16, tile_add_f16, tile_max_f16, tile_min_f16 |
| plan_bytes | 1,328,208 |
| num_bufs | 647 |
| hex_bytes | 19,203,744（全图权重 hex 总量） |
| notes 关键行 | `GlobalAveragePool '472' lowered via xmnpu_kernels_pool gap_f16 (f32 accumulation)`；`Gemm 'Gemm_104' lowered as 1x1 conv on materialized A '472' (K=1280, N=1000)` |
| 耗时 | compile_elapsed_s 1.0202；local interpret_ms 1046.185 |

### 2) plan.xkg 实际结构（统计脚本：按行首 `node `/`buf ` 计数）

- node 行 2554；最后一个 head conv：
  `n745_s_gemm_output convSplitHW.elf convSplitHW`，TMA A=`v_472` [1,1,1280pad? 见 u32]，
  W=`s_gemm_output__w`，u32: `p5=40960, p6=2048, p7?=2580480, H=1,W=1, ...`。
  紧随 `n746_tile_add_f16 DemoAddKernel`：`s_gemm_output + bias_output_0a2a1821 -> v_output`，dispatch=2。
- head buffer：
  - `s_gemm_output__w` = **2,584,576 B**（payload 2,580,480 B = 1008×1280×2）
  - `s_gemm_output` / `bias_output_0a2a1821` 各 **6,112 B**（1008×2 + 4096 对齐）
  - `v_output` 4,096 B（真实 2016 B payload）
- GAP（`pool596`）：
  - 149 node 行：98 gather + 48 f32 add + 3 转换/缩放
  - 临时 buffer 合计 3,125,276 B，其中 `v_472__pool596_x32` 254,976 B（中间 f32 展开）
  - 最终 `v_472` 6,656 B（1280 f16 + 4096 对齐）；`v_472` 随后作为 rank-2 A 喂给 1×1 conv。
- 对比 `xmnpu_convgen.estimate_gap` / `gap_classifier_params(7,7,1280,1000)`：
  weight_bytes=126,443,520，hex=252,887,040，OC_pad=1008，C_pad=1280，exec_macs=63,221,760；
  若走全窗 conv，需要 126MB 权重且 stock conv smem/行切分也未必适配。

### 3) 为什么没有触发 `gap_classifier_f16`

- kc-ir `_lower_gap` 生成 `view kind=gap`，`_lower_reshape` 展平视图仍保留 gap 语义；
  `_lower_gemm` 在 `A` 为 `flatten` view 时才走 full-window conv；GAP 已被物化为 rank-2 `[1,Cp]`
  （`_materialize_gap` 产出），因此走 `ar["rank"] == 2` 的 1×1 conv 物化分支。
- 这是当前最优路径；全窗 GAP 融合只适合 GAP 后紧接 MatMul 且空间小（2×2/4×4）的模型，
  MobileNetV2 的 7×7 全窗权重不划算。
- 顺带修正 `notes/xmnpu-conv-general.md` 的两处措辞：`MAX_WEIGHT_BYTES` 默认是 **256 MiB**，
  因此默认 guard 并不会拒绝 126.4 MB 的全窗权重（只有显式传 `max_weight_bytes=1MiB` 才拒绝）；
  真正让它不实用的是 126 MB 权重/253 MB hex 与 49× 额外 MAC，而非默认 guard。已改正该 notes 文字。

## 风险与建议

1. **单段运行前提**：plan node 数 2554 < 3000（runner `--split-nodes 3000` 默认），MobileNetV2 不需
   额外分段；但 plan 1.33MB、hex 19.2MB 的 staging/in-file 列表必须完整（kc-guard 已定位 mnist fault
   是 staging 漏传 hex 常量，不是内核；本预研不涉及该修复）。
2. **GAP 归约 149 node 是当前最大展开成本**（约占 plan node 5.8%）：后续若要优化性能，可在
   P2 写单个 f32 累加 GAP 内核（7×7×1280→1280），把 98 gather + 48 add 合并成 1 个 kernel 节点；
   不影响当前正确性。
3. **精度**：GAP 当前用 f32 累加后乘 1/49 再 cast f16（`scaleF32U64` 魔数 1017589509 = 1/49 f32 位模式），
   好于 f16 逐项加；head 1×1 conv 后 f16 bias add 与整体 f16 容差仍按 M1 口径；详见 kc-model 的
   MobileNetV2 2/1000 超差讨论（误差零均值、std≈0.01，倾向 f16 累积而非 layout/conv bug）。
4. **7×7 真机探针**：本路径实际只用 `convSplitHW` 1×1（C=1280/OCpad=1008，p5+p6? 需核对 preflight）
   与已有 pool/gather 原语，不需要新的 7×7 conv 形状；若将来要启用 `gap_classifier_f16` 于 7×7，
   应先做小图真机探针（4×4/7×7）并确认 126MB 权重可接受性（不建议）。

## 复现命令（只读分析）

```bash
python - <<'EOF'
# 统计 plan node/buffer 与 pool596、head 权重（见上表）
lines=open('/tmp/xmnpu_m1_e2e/mobilenetv2/plan.xkg').read().splitlines()
nodes=[l for l in lines if l.startswith('node ')]
print(len(nodes), sum('pool596' in l for l in nodes))
EOF
tools/mlvenv/bin/python - <<'EOF'
import json
r=json.load(open('models/reports/m1_mobilenetv2.json'))
print(r['checks']['compile']['lowering'])
EOF
```

（只读；未修改任何共享代码/模型/报告；仅追加本预研 note 与修正 conv-general.md 措辞。）
