# Q65：Q64 Route A stock GEMM OC>64 flatten/batch 主机测试独立复核

## 结论
**PASS**。Q64（d236f44，2 文件 +490：测试 459 行 + 笔记 31 行）无生产代码改动；测试真实驱动
import_onnx→lower_graph(f16)→compile_graph→interpret→XC.compile_model bundle，非常量自我验证；无跳过/伪通过；
容差 Path C atol/rtol=2e-2 与 roadmap §0 默认一致，且用逐元素 np.isclose（严于 max_abs≤atol+rtol·max|ref|
聚合式）；观测 max_abs 0.000114–0.000361 比 atol 低约 55–175×，非掩盖误差。

## 实跑（主机离线，主仓 tools/mlvenv/bin/python）
- test_xmnpu_gemm_oc_flatten_batch.py：**34/34 PASS**（与声称一致）；test_xmnpu_gemm_oc_bundle.py **23/23**、test_xmnpu_gemm_chunking.py **67/67**。
- test_xmnpu_guard.py **214/214 PASS**——需补全 artifacts 夹具 symlink（gitignored）；裸 worktree 因缺夹具失败（115F/66E）属环境问题而非 Q61/Q64 回归（Q64 不触生产代码；补夹具后通过）。复核结束已清理 symlink，git status 干净。

## 独立抽核（自写脚本，fp64 K 降序累加参考，不复用 Q64 测试代码）
- flatten C=64,H=4,W=4,N=128（K=1024）：max_abs=0.000344 ≤ 0.02+0.02·0.7866=0.0357 ✓；conv 节点 W=19/KW=4/pad=0/H=4/C=64/OC=128，conv_width_pad=1/conv_stock=1/gemm_fused_conv=1；bundle ok、preflight guard ok、elfs=2。
- batch B=2,M=4,K=64,N=128（shared B）：max_abs=0.000117 ≤ 0.02+0.02·0.2665=0.0253 ✓；2 个 conv W=16/KW=1/pad=0/H=4，conv_width_pad=2；bundle ok、guard ok。
- 几何算术：OW=1→delta=(-1)%16=15→flatten pW+15=19、batch 1+15=16，OW2=align16=16 ✓。
- 代码依据行号全部核实：_emit_gemm_stock_conv tools/xmnpu_lowering.py:6667、非方窗 _NeedConvGen :6692-6694（KH!=KW；guard 方窗限定 tools/xmnpu_conv_geometry.py:243-246）、N=1 限制 :7579-7581、flatten 调用点 :7593、batch 调用点 :7889、_lower_matmul_batch :7715。

## 问题分级
无 P0/P1。**P2×2**：(1) 未显式声明累加顺序（AGENTS.md §5 要求声明累加顺序+容差；Q64 仅声明 fp64 累加）——本复核 K 降序参考同裕度通过，实证 2e-2 容差下顺序无关，建议 docstring 补一行；(2) flatten N>1 的 E_LOWERING 诊断无负例测试（:7579-7581 限制仅文档化），建议补一条负例。

## 限制与后续
1. 均主机 interpret/bundle；OC>64 flatten/batch 真机（玄戒 O3）执行未验证，需后续真机窗（最小规模、持锁、超时）。本复核不触设备、不 push。
2. flatten 全窗 stock 需方窗（KH==KW），非方窗回退 convgen（数值仍正确）；flatten 融合需 N=1，batch M>1 flatten 不支持（Q64 笔记已记录）。
3. bundle/guard 测试依赖 gitignored artifacts 夹具，裸 worktree 需临时只读 symlink（用毕清理）。
