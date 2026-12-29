# P2-AB2b-M8N 生产化缺口梳理（Q105，主机只读）

> 2026-12-29；本地 Qwen 子代理，主机只读/离线；不触设备、不改代码/工具/guard/阈值/QA/README/SDK、不 push；仅新增本笔记。
> 工作树 `.worktrees/qwen_ab2b_m8n_prod`，分支 `qwen/p2-ab2b-m8n-production-gap`，基线 `9898eaa`。背景：用户 m04387「AB2 完整实现后再 v1.0」；Q102 完成定义；beam 候选 C（p0b-next-design §3）认为 M8N 与 dispatch=2+C box1 可作生产替代、C box>1 非 v1.0 前置。本笔记仅基于仓库实际证据。

## 1. 结论摘要
- M8N 目前是**探针专用**：生成器/plan/guard 合同/测试已入 main，但**无 IR 节点、无 lowering、无 CLI opt-in**，不能作生产内核；最小接入路径明确（§3）。
- **支持** M8N 作 AB2 f32 固定几何（M=8,K=8,N=512）opt-in 生产替代（全 8 行 bit-exact 单窗证据 + dispatch=1 避开未解语义）；**不支持**其作「AB2 全解」、通用 GEMM 或 Gate M2 达成。
- 通用 GEMM 生产默认仍 Route A（MatMul→1×1 conv f16，dev-verify 单窗 PASS max_abs 0.00088），M8N 不替代、不宣称验收变化。既有设计 `notes/xmnpu-p2-m8n-production-plan.md`（M1–M4）：本基线下 **M1 已闭合**（guard 合同合并、QA 30 项），**M2 未开始**（graph_compiler/lowering 无 gemm/m8n 痕迹）。

## 2. 当前状态表
| 项 | 状态 | 证据（本基线核实） |
|---|---|---|
| M8N 单窗 PASS：8 节点共享 B box8、K=8、C box1、dispatch=1，16384/16384 bit-exact | 已证 | notes/xmnpu-p2-ab2b-m8n.md §7（ts 20261229_004200） |
| M8N 生成器/plan/guard 合同/测试 | 仅探针，已入 main | tools/xmnpu_p2_tma_probe_m8n.py（1161 行）、…_run.py、test（16 项）；guard.py:8277/:9011/:10473/:14319/:15761 |
| QA 30 项含 m8n/w2/w3/w4a | 主仓存在但 runner gitignored | 主仓 artifacts/xmnpu/qa/run_local_tests.py:47-50；toolchain-status.md:49；AGENTS.md:47 仍写 26（stale，lead 裁决） |
| Route A f16 conv GEMM | 设备已验证（单窗） | xmnpu_onnx_importer.py:3293/3337 → xmnpu_lowering.py:7366 _lower_gemm → xmnpu_convgen.py:1365 lower_gemm |
| P0-D-safe（B box8+dispatch=2+K=2、C box1、rows0+1 正确） | 已证 | notes/xmnpu-p2-ab2b-p0d-b8-device-result.md |
| GEMM f32 IR 节点 + M8N lowering + CLI opt-in | 未实现 | graph_compiler.py:233 OPS 无 gemm（grep gemm/matmul/m8n/ab2b 零命中）；无 --gemm-backend |
| 生成式后端发 B box8/8 节点共享 B；interpret 覆盖 AB2b f32 | 未实现 | tilegen.py:72 box_rows=1；tileir.py:581-590 拒 row_tiles>1；tileir.py:28 B 窗 0x2000 硬编码；graph_compiler.py:1242 interpret() |
| f00/f10 语义、C box>1/C_SETUP、B 窗 0x8000 立即数、dispatch 泛化、K>8；性能受控 A/B | 阻塞/无 | xmnpu_isa.py:236-237 仅分类；Q102 §1；Q56 §4；Q47 G-P2-1 |

## 3. 最小生产接入路径（M8N opt-in）
取舍：**推荐 M8N 三角形**（8 节点×dispatch=1×K=8，全 8 行 bit-exact）作 f32 固定几何替代；dispatch=2+C box1（P0-D-safe）仅 2 行且只有 K=2 证据，作轻量替代不足以覆盖 K=8。两者均 opt-in，默认仍 Route A。

具体改动：① IR：graph_compiler.py OPS（:233）新增 opt-in op `gemm_f32_m8k8_ab2b` + interpret（:1242）两步 rn oracle（无 FMA，复用 m8n.py:570 simulate）；几何不符→E_GEMM_M8N_GEOMETRY，fail-closed。② Lowering：发 8 节点共享 B 布局（buf ab 32768B/c 16384B；subbuf a<d>=ab+d*2048、b=ab+16384、c<d>=c+d*2048），复用 graph_compiler.py:559 add_alias/:1226 subbuf writer；**runner 无需改**（xmnpu_kgraph_run.cpp:851 build_tma_desc 通用、:1544-1553 subbuf 原生）。③ 内核：复用 192 词 ELF（sha fa430f55…，与 B8 逐词相同）；guard 合同已合并，仅需通用 TMA 路径补 p3[1]∈{1,8} 等值校验（guard.py:10942 现仅查 p3[2]）。④ CLI：xmnpu_compile.py 加 `--gemm-backend {conv,ab2b-m8n}` 默认 conv。⑤ 测试/QA：新增 IR/lowering/interpret bit-exact 测试；QA runner gitignored 可复现性问题需 lead 裁决。⑥ 文档/SDK 同步。

可完全复用已证几何：B box8（0x4000B）、K=8 静态展开、8 节点、A/C box1、dispatch=1、窗 A[0,0x800)/B[0x8000,0xC000)/C[0x4000,0x4800)、block=512、shared=0x20000。不阻塞项（M8N 原样使用已验证组合、不依赖未决字段）：f00/f10 语义、C box>1、dispatch>1 泛化、B 窗立即数语义、K>8/split-K。

风险：固定几何（非 512 N/K>8/批/多 tile 不支持）；无性能 A/B；waived=18（7 个 sync4 d60 未解码形式）入生产 guard；不得把 M8N PASS 外推为通用 GEMM。

## 4. 「C box>1 不必作生产前置」边界
**成立**。依据：多行 C 输出无需 C box>1——AB2a（dispatch=8×box1 写 8 行）、M8N（8 节点×box1 全 8 行 bit-exact）、P0-D-safe（dispatch=2+C box1 两行正确）均已证；C box>1 仅「单节点多行 C」生成式内核探索（Gate M2 后优化）需要。p0b-next-design.md §3 候选 C 已建议降为后续研究项。**边界**：Q102 §3 把「C box>1/C_SETUP 依据（G4）」列为「AB2 全解」必须项——那是 AB2b 语义完备口径，非生产使用口径，两者不矛盾；C8 仍阻塞（3-desc C_SETUP 恒 23 词/f10=0x1006/C 恒 box1，2-desc C_SETUP 不可搬）。

## 5. 未解项/不能声称项
- 不能声称：M8N 生产可用、Gate M2 达成、验收口径变化、通用 GEMM、K>8、性能结论、设备批准。
- 未解：f00/f10 解码、C box>1 权威样本、B 窗 0x8000 差分、dispatch 泛化、K>8/split-K、性能 A/B、runner SHA 代码级门（G1）、QA runner git 可复现、AGENTS.md 计数同步。
- M2（IR/lowering/opt-in）未开始；M3 设备窗需 lead 批准（建议先完成 Route A flatten/batch 真机）。

## 6. 可复现验证命令（只读）
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/qwen_ab2b_m8n_prod"
/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python -m unittest tools/test_xmnpu_p2_tma_probe_m8n.py   # 16/16
grep -n "AB2B_M8N_CONTRACT" tools/xmnpu_guard.py                         # :8277 合同已入 main
grep -in "gemm\|matmul\|m8n\|ab2b" tools/xmnpu_graph_compiler.py        # 零命中=无 IR 节点
```