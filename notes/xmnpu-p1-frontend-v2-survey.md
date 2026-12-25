# P1 ONNX 前端 v2 差距调查（主机）

## 现状
- importer v2 已支持 77 个 ONNX op（Add..Where、Conv/QLinearConv、Gather/Slice/Pad/Concat/Split、Reduce*、Softmax、BN/IN、Resize、Quantize/Dequantize、Cast、Constant/Shape/ConstantOfShape 等）。
- 已具备：graph/initializer/attrs/opset、shape/type 推导、广播推导、常量折叠、算子分解（部分）、校验与报错。
- 不支持（_UNSUPPORTED_HINTS）：If/Loop/Scan、TopK、Einsum、Scatter*、LayerNormalization（建议分解）、Erf/Gelu、ArgMax/ArgMin、Range/Compress/NonZero 等。

## 差距矩阵
| 维度 | 现状 | 缺口 |
|---|---|---|
| 算子覆盖 | 广（77） | Scatter、LayerNorm、Gelu/Erf、ArgMax/Min、TopK |
| shape/type 推导 | 静态 shape + 广播 | 0-dim/动态 shape 仍受限 |
| 广播 | numpy 风格 | 错误信息已有形状，但无 axis 级别定位 |
| 常量折叠 | 有，预算控制 | 无 |
| 算子分解 | 部分（GAP+Flatten+Gemm） | LayerNorm/Scatter 未分解 |
| 诊断 | E_* 清晰 | broadcast 异常路径依赖 ValueError |

## 本分支增量
- 无代码改动：对 `_broadcast_shapes` 改为 XmnpuError 会破坏 10+ 处 `except ValueError` 路径，风险大于收益；保持现状。
- 建议后续：在 importer 层增加 LayerNorm→ReduceMean/Sub/Pow/Mul/Add 分解（需多节点生成支持）或 Scatter 支持；或增强 broadcast 诊断（axis 级）在 handler 层。

## 测试
- `tools/mlvenv/bin/python tools/test_xmnpu_ir.py`：35/35 passed（基线）。

## 风险
- 共享大文件 importer 4704 行；多节点分解需架构改动；未触设备/阈值。
