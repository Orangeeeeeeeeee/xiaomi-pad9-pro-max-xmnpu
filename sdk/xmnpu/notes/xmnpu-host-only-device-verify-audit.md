# host-only 分支真机执行路径盘点（Q21 设备审计）

日期：2026-12-28。范围：**只读审计与文档整理**，未改代码、未触设备（无 adb/su/NPU/推送/设备锁命令）、未联网、未 push。
工作区：worktree `.worktrees/qwen_device_audit`，分支 `qwen/device-verify-audit`，基于 main `243a8f7`。
读取方式：`git diff main...<hash>` / `git show <hash>:path` / grep，未 checkout、未复制大文件。

## 0. 摘要表

| 分支 | 改动范围 | 真机执行路径 | 现有设备证据 | 最小单窗可行性 | 需用户授权 |
|---|---|---|---|---|---|
| `qwen/maxmin-ncl1d` @9b79ceb | 仅笔记+host 测试，无 lowering 代码改动 | 仅部分 | 无（host-only） | 低 | 是 |
| `qwen/softmax-ncl-axis2` @4ca4125 | lowering +118 行 + 测试 | 仅部分 | 无（host-only） | 低 | 是 |
| `qwen/layernorm-ncl1d` @aec83ec | lowering +345 / importer +13 / ops +5 + 测试 | 仅部分 | 无（host-only） | 低 | 是 |
| `ds/p2-gemm-shapes` @6ca16ad | convgen +247 / lowering +60 / 预算+测试 | 仅部分 | 无（host-only，stock conv 已验证但新形状未上机） | **高** | 是 |
| `ice/p2-rowfallback` @bb0a55b | 纯证据映射包，无代码改动 | 仅部分 | probe 真机 PASS，GC wrapper 本体 NOT RUN | **中** | 是 |
| `parent/p3-contract-tests` @2da7ef1 | 仅 host 契约测试，无生产代码 | 无 | 无（host-only 静态契约） | 不需要 | 否 |
| `qwen/preflight-budget-zero` @bc4cbfc | host preflight 语义修复 | 无 | 无（host preflight） | 不需要 | 否 |
| `ice/p2-tma-fields` @6d1d8e6 | 离线审计，仍阻塞 | 无 | 无（阻塞，无 ELF/plan） | 不需要 | 否 |
| `ice/p3-runner-audit` @86d3f3f | 离线审计笔记 | 无 | 复述既有笔记，非本轮复测 | 不需要 | 否 |

判定基准：设备链路 = ONNX→IR v2→`lower_graph`→`compile_graph`→plan(.xkg)→ELF→runner `xmnpu_kgraph_run`。
「仅部分」= lowering 产出能进 `compile_graph` 出 plan、所用原语设备可执行，但**无设备证据**、测试 host-only、特定配置未真机。
「无」= 仅 `GC.interpret`/host 测试/静态契约/审计文档，不产出设备 plan。

## 1. qwen/maxmin-ncl1d @9b79ceb（Q16 Max/Min NCL1d）

- 改动：`notes/xmnpu-p1-ncl1d-maxmin.md`(137) + `tools/test_xmnpu_onnx_ncl1d_maxmin.py`(633)。**无 lowering 代码改动**。
- 实现依据：Max/Min 已由既有 `_lower_elementwise` 覆盖——`tools/xmnpu_lowering.py:155` `ELEMENTWISE={Add,Sub,Mul,Max,Min}`；`:2103 _lower_elementwise`；`:192-193` strategy `tile_max_f16`/`tile_min_f16`；`:7613-7614` dispatch。tile op 属 `TILE_OPS`(`xmnpu_graph_compiler.py:286`，18 个 `tile_*_{f32,f16,u8}`，对应 ELF `demo_add_*.elf`，真机 18/18 PASS)。
- 测试：`tools/test_xmnpu_onnx_ncl1d_maxmin.py:82-97 run()` = `LM.lower_graph`→`GC.compile_graph`→`GC.interpret`（**host-only**），双参考 numpy fp32 + onnxruntime ORT(opset13)。80 passed（正 67 + 负 13），最大误差 numpy=0.010704 / onnx=0.010702（ATOL=2e-2）。
- 设备路径：**仅部分**。产出进 `compile_graph` 出 plan，tile op 设备可执行；但分支无设备证据、ncl1d 配置未真机。笔记 §7 明确「仅主机/离线，待真机验证」。
- 附带发现：onnx 1.24 `ReferenceEvaluator` 对 BatchNormalization 有缺陷（手算 [1,2,3] 期望 [3,5,7]，ORT [2.99999,4.99998,6.99997]✓，RefEval [2.627344,4.661524,6.695704]✗）→ ONNX 参考改用 ORT。

## 2. qwen/softmax-ncl-axis2 @4ca4125（Q17 rank-3 NCL Softmax axis=2）

- 改动：`notes/xmnpu-p1-ncl1d-softmax-axis2.md`(87) + `tools/test_xmnpu_onnx_ncl1d_softmax.py`(35改) + `tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py`(464新) + `tools/xmnpu_lowering.py`(+118)。
- 实现：新 helper `_lower_softmax_ncl_axis2(r0,node,out,out_shape)`（`_lower_softmax` 后）：rank-3 NCL axis=2(L) 三步——物化（per-(n,c) `copy2d` rows=L, copy=1, src_row=Cp, dst_row=1）→ 归约 `softmax_f16`(rows=N*C, cols=L, cp=cpL) → 写回（`copy2d` src_row=1, dst_row=Cp, out_bytes=N*L*Cp*2）。`_copy2d`(`:872`) 新增可选 `out_bytes`。axis=1(C) 走既有 `softmax_f16` 不变；axis=0(N) fail-closed（无 strided-batch 原语）；超限 rows=N*C>60000 / cols=L>65535 / Cp>65535 / rows>32768 → `E_LOWERING`。
- `softmax_f16` 设备路径：`tools/xmnpu_ops.py:80` 注册、`:854 _expand_softmax`、`:1387 expand_ir`——展开为设备原语 copy2d/dense_f16_f32/reduce(max,sum)/tile_sub_f32/tile_max_f32/exp poly/Newton 倒数/dense_f32_f16/zero。限制 MAX_ROWS、cp%8==0、cols≤cp、cp≤MAX_DIM、cols≤MAX_DIM。`tools/test_xmnpu_ops_kernels.py:19-20` 注「无设备访问，device verification gated until lead releases device」。
- 测试：`:81-93` lower_graph→compile_graph→interpret（host-only），双参考 numpy fp32 + ORT。新 32 passed（最大误差 0.001510）+ 旧 25 passed。回归 lowering 311/311、ir 36/36、conv1d 13/13、p1_extra 65/65。无 kernel/ELF/plan ABI 改动。
- 设备路径：**仅部分**。softmax_f16 经 XOPS 展开设备原语，但无设备证据。

## 3. qwen/layernorm-ncl1d @aec83ec（Q18 LayerNorm NCL1d）

- 改动：`notes/xmnpu-p1-layernorm-ncl1d.md`(94) + `tools/test_xmnpu_onnx_layernorm_ncl1d.py`(592新) + `tools/xmnpu_lowering.py`(+345) + `tools/xmnpu_onnx_importer.py`(+13) + `tools/xmnpu_ops.py`(+5)。
- 实现：importer `_op_LayerNormalization`(~3527) 动态分解 `ln_axes=range(axis,rank)`（修正旧只取 [axis]），stage1 全 f32（Mean/Sub/Mul/ReduceMean/Add/Sqrt/Div/Mul）再 Cast。lowering：`_ncl1d_broadcast`(~2118 copy2d 无 stride-0 TMA)、`_ncl1d_const_bias_buf`(~2211)、`_lower_elementwise` 允许 ncl1d 广播、Sqrt/Div 增 ncl1d 上下文（var+eps 可证正）、reduce 新增 rank==3 na∈{1,2} keep==1 两段归约 (C,L)→[N,1,1]、Identity 透传 ncl1d。`xmnpu_ops.py _reduce_flat_rows`(~492) D==1 分支 dst_row 由 outer 改 1（修复 L=1 reduce）。
- 测试：`:204-220` lower_graph→compile_graph→interpret（host-only），numpy fp64 + ORT 1.32 双参考，F16_ATOL=RTOL=5e-3，82 检查全过。回归 lowering 299过/12败（12败=worktree 缺 ELF bundle 夹具 `[E_BUNDLE]`，**非回归**）、ir 36/36、conv1d 13/0、bn1d 41/0、gap1d 111/0、conv1d_batch 19/0。
- 设备路径：**仅部分**。分解为设备原语，但无设备证据。

## 4. ds/p2-gemm-shapes @6ca16ad（P2 GEMM/MatMul 扩形）

- 改动：`notes/xmnpu-p2-gemm-shapes.md` + `notes/xmnpu-p2-gemm-budget-report.md` + `tools/xmnpu_convgen.py`(+247) + `tools/xmnpu_lowering.py`(+60) + `tools/xmnpu_p2_gemm_budget.py`(355新) + `tools/test_xmnpu_gemm_chunking.py`(513新)。
- 实现：GEMM/MatMul 归一化物理 `[M,C_pad]` 经 1×1 conv（H=M, W=1, C=C_pad, OC=OC_pad, OC_pad=align16(N), C_pad=align16(K)）。stock conv 路径（`_stock_conv_fits` 单节点 p5+p6+p7<0x80000）或 convgen 行/OC 分块。新 `gemm_f16_limits()`(convgen:1063)、`_gemm_wrap_error`(:1098)、`_plan_oc_chunks(g,policy)`(:481) 新 balanced 策略（默认 greedy 字节一致）、`_lower_gemm`(lowering:6841，分支 7148 M>1 溢出走 `lower_gemm(rows=True, oc_chunk_policy="balanced")`)、`_lower_matmul_batch`(:7190 per-batch 溢出)。安全域 M≥1/N≥1/1≤K≤8176；**K≥8177 清晰拒绝**（需 split-K/新 ELF，不做）。
- 预算报告：actual=MatMul ONNX→`lower_graph(f16)`→`compile_graph`（主机离线，无设备/无解释执行），plan nodes/bytes 精确计数；明确「不构成性能或真机达标声明」，exec MAC 膨胀 16–16.1×（1×1 conv 宽度对齐固有）。
- 测试：`test_xmnpu_gemm_chunking` 67 PASS（最坏 max_abs=0.002172，ATOL=RTOL=2e-2）、convgen 43/43、onnx_gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、gemm_transa 63、gemm_transa_dynamic 23、lowering 311/311。
- 设备路径：**仅部分**。conv 节点设备可执行（stock convSplitHW 已验证，见 §6），但新形状无设备证据、host-only。

## 5. ice/p2-rowfallback @bb0a55b（P2 rowfallback）

- 改动：`notes/xmnpu-p2-codegen-audit.md`(79) + `notes/xmnpu-p2-rowfallback-closure.md`(120) + `tools/test_xmnpu_p2_rowfallback_gc_evidence.py`(210新)。**纯证据映射包，无代码改动**。
- 现状：GC 已接 `row_fallback=True`（`xmnpu_graph_compiler.py:988` 起逐行展开+subbuf 行别名+串行边），但 `xmnpu_guard.py:1105-1145` GC wrapper 精确 SHA 仅「device evidence mapping only (GC wrapper NOT RUN)」。
- probe 本体真机 PASS（2026-12-22 09:51/09:53 单次，1024/1024 f32 bit-exact，out sha=5dd41c78…4dd8，boot_id 同一无重启）。scalar/rowparam 两 GC wrapper ELF 与 probe `.k_text` 字节一致（仅 `.strtab/.symtab/e_shoff/大小` 因 module 名不同），GC plan SHA 与 probe plan 不同（节点命名 `n0_tile_pointwise__r*` vs `row*`）。f16u8 rowparam wrapper(170d58ef…) 仅 allow-waiver PASS，`--template-policy` 仍 `TEMPLATE_*`（同 c31 wide），**不可上机**。
- 不变式：仅 row_fallback opt-in、tile_pointwise v1、2≤rows≤512(`ROW_FALLBACK_MAX_ROWS`)、width 1..512、stride==width、每行 dispatch=1/block=512/traversal=0/shared=0x20000/TMA 行维1。
- 测试：tileir_rowfallback 16/16、p2_probes 55/55、新 gc_evidence 23/23、QA 26/26（首跑 25/26 缺夹具 `fsr4_real_capture/r1080`，补只读链接后 26/26）。
- 设备路径：**仅部分**。GC wrapper 有设备路径（guard 白名单 SHA），probe 真机 PASS，但 GC wrapper 本体 NOT RUN。

## 6. parent/p3-contract-tests @2da7ef1（P3 分段/预算/guard 契约测试）

- 改动：`notes/xmnpu-p3-split-contracts.md`(69) + `tools/test_xmnpu_kgraph_bundle.py`(12) + `tools/test_xmnpu_kgraph_runner_lifecycle.py`(20) + `tools/test_xmnpu_p3_split_contract.py`(171新) + `tools/test_xmnpu_runner_preflight.py`(87)。**仅主机契约测试，无生产代码改动，无设备**。
- 锁 4096 节点/3000 段契约跨 4 层：`xmnpu_compile.compute_plan_segmentation`、`xmnpu_runner_preflight.preflight`、`xmnpu_e2e_model.stage_device_artifacts`、`xmnpu_guard.validate_plan`（非阻塞不可豁免 WARN>4096）。阈值语义不变。`test_xmnpu_p3_split_contract.py:1-13` host-only（"no device"）。Next-4（R1c shared-alias 设备 smoke）仍未执行，需用户授权。
- 设备路径：**无**（host-only 静态契约）。

## 7. qwen/preflight-budget-zero @bc4cbfc（preflight budget 0 语义）

- 改动：`notes/xmnpu-p3-preflight-budget-zero.md`(60) + `tools/test_xmnpu_runner_preflight.py`(+42) + `tools/xmnpu_runner_preflight.py`(+20)。**host-only preflight 语义修复**。
- C++ runner `reuse_fd_budget()`（`tools/npu/src/xmnpu_kgraph_run.cpp:2048`）：`if(o.reuse_fd_budget>0)return;` 否则 cap=32768、rlimit 回退、`cap>128?cap-64:cap/2`；`GraphOpts.reuse_fd_budget` 默认 0（`:837`）。Python 镜像 `_compute_reuse_fd_budget()` 原对显式 0 直接 return 0 → 误报 rc=12（budget_exceeded）。修复：0 视为未设置走 rlimit/默认回退；负数/非整数（含 bool）抛 `RunnerPreflightError`；提示改 "must be 0 (unset) or a positive integer"；CLI `--reuse-fd-budget` help 补 0=unset。
- 新 4 测试（共 18）：zero→32704（cap-64）、rlimit=1000→936、边界 128→64/129→65。
- 设备路径：**无**（host preflight 预检，不产生设备 plan；修复误报）。

## 8. ice/p2-tma-fields @6d1d8e6（有余力项）

- 改动：`notes/xmnpu-p2-tma-field-evidence.md`(159) + `tools/check_xmnpu_p2_tma_field_evidence.py`(132新)。**离线审计，仍阻塞**。
- 结论：仓库无可审计证据唯一确定 3-desc B box8 所需 f00/f10/窗口字段，**不能构造合法 probe D 配方**（不猜 f00/f10 低字段/不猜 B/C 窗口基址）。plan TMA 64B 描述符字段可审计（`xmnpu_kgraph_run.cpp:851-879 build_tma_desc`；`xmnpu_elf_run.cpp:176+ build_tma`）但不含 kernel-text f00/f10/cfg。kernel-text f00/f10 仅 ISA 草案分类（`xmnpu_isa.py:236-237`）无 bitfield 解码。gather 反例（f10 固定 0x1a00e，P3[1] 1..128）否定「f10 低字段=box rows」。AB2b blocker 维持。
- 设备路径：**无**（审计，无 ELF/plan，阻塞）。

## 9. ice/p3-runner-audit @86d3f3f（有余力项）

- 改动：仅 `notes/xmnpu-p3-runner-audit.md`(141)。**离线审计笔记**。
- 复述既有笔记设备结果（R2 常驻 `--reuse-stream` 1080p 14/14；R1 常驻 graph 原型失败 SIGSEGV exit139/SIGABRT exit134；R1c `--reuse-subgraph` barrier+cache flush 1080p 62段 14/14 PASS，生产 binary sha e3fd69a2…；R1c chain1500 stale read 根因=subgraph 缺 kernel→kernel barrier，加 `midaSubgraphAddBarrierNode(mode=0)` 修复已证）。明确「设备结果均为既有笔记复述，不代表本轮真机复测 PASS」。能力缺口：通用 runner 无异步流水/零拷贝/dmabuf/权重常驻；preflight 无设备 fd 实测时 handle 检查 not_checked。
- 设备路径：**无**（审计文档，无新设备路径）。

## 10. 优先建议（按投入/风险排序，仅方案不执行）

**最值得先做真机单窗的 1–2 项：**

1. **ds/p2-gemm-shapes — stock conv 路径小 GEMM**（投入低、风险低）。
   理由：stock convSplitHW 已重设备验证（19/19 qconv、12/12 conv_graph）；选小形状（如 M=4, K=64, N=32，单节点 `_stock_conv_fits` 路径 p5+p6+p7<0x80000）可端到端验证 GEMM→1×1 conv 映射，不触 convgen 分块新路径。
   最小单窗方案（**未执行，需用户授权+设备窗口**）：
   - 夹具：本地生成固定种子 ONNX MatMul（静态 shape [4,64]×[64,32]）+ host golden（numpy fp32/ORT）。
   - 编译/校验：`lower_graph(f16)`→`compile_graph`→生成 plan/ELF 到受控临时目录（不入库）；离线 `xmnpu_guard.py --elf <tmp>.elf --allow-waiver --template-policy` 须先 PASS。
   - 设备单窗命令模板（**未执行**）：
     `adb connect 192.168.233.158:5555` → `adb shell "su -c 'id'"`（确认 root）→ `adb push <elf/plan/input> /data/local/tmp/fsr4_npu/` → `adb shell "su -c 'cd /data/local/tmp/fsr4_npu && flock -w 60 .devlock timeout 30 ./xmnpu_runner --plan <plan> --in ... --out ...'"` → `adb pull <out>` → `sha256sum` 比对 host golden。
   - 预期判定：boot_id 前后一致、无重启、StreamSync/DeviceSync=0、输出与 golden 在 f16 容差内一致。失败回退：立即终止、记录输入参数、离线仿真复现，不得同配置真机重试。

2. **ice/p2-rowfallback — GC wrapper scalar/rowparam 单窗**（投入低、风险中）。
   理由：probe 本体已真机 PASS（bit-exact）、GC wrapper SHA 已 guard 白名单、`.k_text` 字节与 probe 一致；跑 GC wrapper plan 可把「device evidence mapping」升级为「wrapper 真机 PASS」。风险中：GC plan 节点命名/SHA 与 probe 不同，runner 等价性未证；事后需更新 guard 注记。
   最小单窗方案（**未执行，需用户授权+设备窗口**）：复用笔记 §5 模板（A 离线 preflight → B 受控临时目录生成 plan/ELF → C 设备单窗 flock+timeout 单次执行 → sha256 比对）。**不**对 f16u8 wrapper 上机（template-policy 不通过）。

**不建议先做真机**：Q16/Q17/Q18 ncl1d 配置——整图设备可执行性未验证（conv1d 生产者 host-only interpret），需先离线确认 ncl1d conv 生产者设备路径再议。

## 11. 限制与未验证

- Q16/Q17/Q18 ncl1d 图（含 Conv1d/BN1d 生产者）整图设备可执行性**未验证**（conv1d 测试 host-only interpret）。
- ds/p2-gemm-shapes 新形状（尤其 convgen 行/OC 分块）**无设备证据**；K≥8177 为拒绝域。
- ice/p2-rowfallback GC wrapper 本体**未上机**；f16u8 wrapper template-policy 不通过；本 worktree 无 c31 wide ELF 实体，无法本地字节复核。
- ice/p2-tma-fields B box8 字段来源**阻塞**，无法构造 probe D。
- Q18 回归 12 败 = worktree 缺 ELF bundle 夹具（非回归）；QA 首跑缺 `fsr4_real_capture` 夹具（补链接后 26/26）。
- 本审计全部为只读 git 读取，**未执行任何测试/设备命令**；文中设备命令模板均为「未执行」示意。

## 12. 读取的分支/commit/文件清单

| 分支 | commit | 读取文件 |
|---|---|---|
| qwen/maxmin-ncl1d | 9b79ceb | notes/xmnpu-p1-ncl1d-maxmin.md; tools/test_xmnpu_onnx_ncl1d_maxmin.py; tools/xmnpu_lowering.py:155,192-193,2103,7613-7614 |
| qwen/softmax-ncl-axis2 | 4ca4125 | notes/xmnpu-p1-ncl1d-softmax-axis2.md; tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py; tools/xmnpu_lowering.py(_lower_softmax_ncl_axis2,_copy2d:872); tools/xmnpu_ops.py:80,854,1387,1494 |
| qwen/layernorm-ncl1d | aec83ec | notes/xmnpu-p1-layernorm-ncl1d.md; tools/test_xmnpu_onnx_layernorm_ncl1d.py; tools/xmnpu_lowering.py; tools/xmnpu_onnx_importer.py(~3527); tools/xmnpu_ops.py(~492) |
| ds/p2-gemm-shapes | 6ca16ad | notes/xmnpu-p2-gemm-shapes.md; notes/xmnpu-p2-gemm-budget-report.md; tools/xmnpu_convgen.py:481,1063,1098; tools/xmnpu_lowering.py:6841,7148,7190; tools/xmnpu_p2_gemm_budget.py; tools/test_xmnpu_gemm_chunking.py |
| ice/p2-rowfallback | bb0a55b | notes/xmnpu-p2-codegen-audit.md; notes/xmnpu-p2-rowfallback-closure.md; tools/test_xmnpu_p2_rowfallback_gc_evidence.py; tools/xmnpu_graph_compiler.py:988; tools/xmnpu_guard.py:1105-1145 |
| parent/p3-contract-tests | 2da7ef1 | notes/xmnpu-p3-split-contracts.md; tools/test_xmnpu_p3_split_contract.py; tools/test_xmnpu_runner_preflight.py; tools/test_xmnpu_kgraph_bundle.py; tools/test_xmnpu_kgraph_runner_lifecycle.py |
| qwen/preflight-budget-zero | bc4cbfc | notes/xmnpu-p3-preflight-budget-zero.md; tools/xmnpu_runner_preflight.py; tools/npu/src/xmnpu_kgraph_run.cpp:837,2048,3451-3452 |
| ice/p2-tma-fields | 6d1d8e6 | notes/xmnpu-p2-tma-field-evidence.md; tools/check_xmnpu_p2_tma_field_evidence.py; tools/xmnpu_isa.py:236-237 |
| ice/p3-runner-audit | 86d3f3f | notes/xmnpu-p3-runner-audit.md |

_最后更新：2026-12-28（Q21 只读设备审计，未触设备）。_