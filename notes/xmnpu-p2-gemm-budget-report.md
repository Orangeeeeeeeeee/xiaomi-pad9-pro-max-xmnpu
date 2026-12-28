# 静态 f16 GEMM/MatMul 预算报告

估算 = `xmnpu_convgen.estimate_conv_f16(H=M,W=1,C=K,OC=N,KH=KW=1,OC_pad=align16(N))`（lowering 物理布局，无模型构建）；实测 = MatMul ONNX → `lower_graph(precision="f16")` → `compile_graph`（主机离线，无设备/无解释执行）。

| M,K,N | policy | path | OC chunks (widths) | row bands | conv nodes | IR nodes est/act | plan nodes | plan bytes | weight B est/act | scratch B | true MACs | exec MACs | expansion |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,16,4 | balanced | stock conv | 1 (16) | 1 | 1 | 1/1 | 1 | 1073 | 512/512* | 1568 | 64 | 4096 | 64.0 |
| 4,64,32 | balanced | stock conv | 1 (32) | 1 | 1 | 1/1 | 1 | 1076 | 4096/4096* | 16640 | 8192 | 131072 | 16.0 |
| 8,1024,256 | balanced | convgen row/OC | 2 (176,80) | 3 | 3 | 11/10 | 73 | 36223 | 524288/524288 | 1183744 | 2097152 | 33554432 | 16.0 |
| 32,512,512 | balanced | convgen row/OC | 2 (304,208) | 7 | 7 | 24/23 | 128 | 65017 | 524288/524288 | 3178496 | 8388608 | 134217728 | 16.0 |
| 64,1024,1000 | balanced | convgen row/OC | 9 (112,112,112,112,112,112,112,112,112) | 72 | 72 | 155/154 | 404 | 238749 | 2064384/2064384 | 10516480 | 65536000 | 1056964608 | 16.1 |
| 128,1280,1000 | balanced | convgen row/OC | 9 (112,112,112,112,112,112,112,112,112) | 234 | 234 | 497/496 | 1513 | 881070 | 2580480/2580480 | 21581824 | 163840000 | 2642411520 | 16.1 |
| 4,4096,64 | balanced | convgen row/OC | 2 (32,32) | 8 | 8 | 23/22 | 537 | 264388 | 524288/524288 | 1589760 | 1048576 | 16777216 | 16.0 |
| 2,8000,16 | balanced | convgen row/OC | 1 (16) | 2 | 2 | 9/8 | 521 | 257254 | 256000/256000 | 1282112 | 256000 | 4096000 | 16.0 |
| 2,10000,3 | balanced | REJECTED | - | - | - | - | - | - | - | - | - | - | - |
| 2,8192,16 | balanced | REJECTED | - | - | - | - | - | - | - | - | - | - | - |

说明：IR nodes est = stock conv 路径为单 conv 节点（1），convgen row/OC 路径为 `plan_nodes_est`（保守上界，实测 IR 节点数 ≤ est）；plan nodes/plan bytes 由编译后的 plan 精确计数（plan bytes = plan 文本 UTF-8 字节数，`xmnpu_compile.py` 同口径）；weight B = convgen 估计的 padded 权重字节 vs 实际权重字节（IR `hex:` 常数输入字节 + conv 节点内嵌 `w_hex` 字节；`*` 表示权重内嵌在 stock conv 节点中）；scratch B 为 convgen 估计；MAC 为逻辑 true M*K*N 与可执行 exec = M*16*C_pad*OC_pad（宽度 1→16 填充导致约 16× 膨胀）。路径 = stock conv（`_stock_conv_fits` 成立，单 conv 节点）或 convgen row/OC 分块。

## 诊断（未支持形状，清晰报错）

- **M=2,K=10000,N=3**: `GEMM [M=2,K=10000,N=3] (lowering layout OC_pad=16, C_pad=10000) not representable by the stock 1x1-conv smem budget: conv weight/OC chunking cannot satisfy p5+p6+p7<0x80000: even 1 output row with the smallest 16-channel OC chunk needs p5=320000 p6=512 p7=320000 (sum=640512) for W_canon=16 C_pad=10000 K=1 (OC_pad=16 full p7=320000); full-OC error: conv row chunking cannot satisfy p5+p6+p7<0x80000: even 1 output row needs p5=320000 p6=512 p7=320000 (sum=640512) for W_canon=16 C_pad=10000 OC_pad=16 K=1`
- **M=2,K=8192,N=16**: `GEMM [M=2,K=8192,N=16] (lowering layout OC_pad=16, C_pad=8192) not representable by the stock 1x1-conv smem budget: conv weight/OC chunking cannot satisfy p5+p6+p7<0x80000: even 1 output row with the smallest 16-channel OC chunk needs p5=262144 p6=512 p7=262144 (sum=524800) for W_canon=16 C_pad=8192 K=1 (OC_pad=16 full p7=262144); full-OC error: conv row chunking cannot satisfy p5+p6+p7<0x80000: even 1 output row needs p5=262144 p6=512 p7=262144 (sum=524800) for W_canon=16 C_pad=8192 OC_pad=16 K=1`
