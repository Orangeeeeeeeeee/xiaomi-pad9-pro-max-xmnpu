# P2 代码生成能力审计与下一步离线增量收敛（iceman，2026-12-28）

> 范围：仅离线读码/读笔记，不跑长回归、不触设备、不改 `tools/` 源码、不改主仓。基线 worktree：`ice/p2-codegen-audit @260e716`。
> 证据源：`notes/xmnpu-p2-gen-capability.md`、`xmnpu-p2-reduce-gemm-design.md`、`xmnpu-p2-tma-loop-decision.md`、`xmnpu-p2-tileir-{interface,loop}.md`、`xmnpu-reduce-anyd.md`；`tools/xmnpu_{convgen,tilegen,tileir,tileir_ops,tileir_loopgen,lowering,guard,reduce_anyd}.py`；测试文件名/def 数（未执行长回归）。

## 1) 当前离线代码生成能力矩阵

| 能力 | 代码/入口（文件:行） | 真机证据（笔记） | 仅本地/离线 | 关键缺口 |
|---|---|---|---|---|
| TileIR 表达式/ELF 生成（pointwise/reduce） | `tools/xmnpu_tileir.py:176` `TileIRError`/IR 核心；`:1507` `_build_body_reduce_v2`；`:2253` `canonical_func_key`。`tools/xmnpu_tileir_ops.py:440` `collect_funcs`；`:494` `node_nodes`（把 `tile_pointwise`/`tile_reduce` 映射为 ELF 节点）。 | `notes/xmnpu-p2-gen-capability.md`：v1/v2/v2b pointwise 真机 PASS（c01–c28 等）；v0/v1/v2 reduce 真机 PASS（23/23，含 SYNC7+SYNC3 修复后）。 | TileIR 本地解释器/结构校验/测试齐全（`test_xmnpu_tileir.py`、`test_xmnpu_tileir_ops.py`）。 | 宽行 `width>512` 仅本地（多 tile 别名）；row_fallback GC 包装器“证据映射 only，GC wrapper NOT RUN”。 |
| TileIR→Graph/Lowering 接入（opt-in） | `tools/xmnpu_lowering.py:296` 构造时解析 `tile_backend`；`:307` `_make_tile_backend`；`:348` 仅接受 `None/"tileir"/backend对象` 且要求 `xmnpu_tilegen` 可用；`:376` 非法值 `E_LOWERING`；`:7925-7955` IO layout 带 `tile_backend`；`:8090/8117` `lower_graph/compile_graph_ir_v2` 透传 `tile_backend`。`tools/xmnpu_graph_compiler.py:988` `row_fallback=True` 由 `TO.node_rows` 逐行展开（行 subbuf 别名+串行边）；`:1002` 列/行子视图用 plan `subbuf` 别名。 | `notes/xmnpu-p2-gen-capability.md`/状态笔记：现有图链真机基线保持（默认不走 tile_backend）。 | `test_xmnpu_compile.py` 28 pass（笔记记录）；tile_backend 默认 off，回归风险受控。 | tile_backend 只做 pointwise/reduce 类接入（`lower_*` 钩子，见 `:3009+` 方向）；无 GEMM/Transpose/通用 Conv 生成式后端接入；无 `loop=` GC 集成。 |
| row_fallback（多行/多 tile 图级展开） | `tools/xmnpu_tileir_ops.py:59` `ROW_FALLBACK_MAX_ROWS=512`；`:988`（GC 侧）逐行展开+串行依赖。设计/证据：`notes/xmnpu-p2-reduce-gemm-design.md` §2（组合式）/rowfallback 记录。 | 独立 row_fallback 探针 scalar/rowparam 真机 PASS（2026-12-22 09:51/09:53，`notes/xmnpu-p2-gen-capability.md`/guard 备注）；但 GC wrapper 3 个 ELF（`tools/xmnpu_guard.py:1105-1117`）标注 “device evidence mapping only (GC wrapper NOT RUN)”，f16→u8 rowparam 变体 `device NOT RUN` 且 template-policy 仍有 TEMPLATE_*。 | 本地：`test_xmnpu_tileir_rowfallback.py`、`test_xmnpu_p2_probes.py` 存在（def 计数 0，脚本式检查）。 | GC 集成闭环缺“wrapper 本体真机”证据；rb2 大 R(600) 单 reduce 真机失败已用行带规避（见 reduce_anyd）。 |
| TileGen（编译期循环展开沙箱） | `tools/xmnpu_tilegen.py:1-120` 明确“sandbox，不接入现有工具”；`:183` `plan_tiling`；`:456` `compile_tile_program`（`loops_mode="expand"`；`alu_kernel` 保留未启用）。导出 `TileProgram/TileBuilder/TileEmit`。 | 无（沙箱，未入 lowering/GC 默认路径）。 | `test_xmnpu_tilegen.py` 12 个 test_def；自测 6 checks（笔记 §8）。 | 未接入 lowering（`tile_backend` 只解析 `tileir`）；无真机模板；loop 元数据仅供未来后端。 |
| LoopGen：`alu_loop_v1`（counted loop 骨架） | `tools/xmnpu_tileir_loopgen.py:1-120` 仅 `alu_loop_v1` 启用（P-M1 骨架，u64 count@slot4，init/step f32；3 word pre-prologue + 3 word hook）；`:842` `supports`；`:1890` `compile_loop`。 | `notes/xmnpu-p2-gen-capability.md`：`aluLoopProbe` len=8 真机 PASS（out[0..7]=1..8）；guard 登记 probe ELF `6502085dd8`（`tools/xmnpu_guard.py:1068-1082`，probe-only，与 `pm1_alu_loop.xkg` 绑定）。 | `test_xmnpu_tileir_loopgen.py` 11 test_def；loopgen 离线默认 479/`--full` 496（笔记）。 | 仅单节点 VMEM 标量流（v4=v12 逐 lane）；`length>1024` 不接受；GC/lowering 未集成 `loop=`；无通用 ALU 计数循环产品化模板。 |
| LoopGen：`tma_loop_v1`（草稿） | `tools/xmnpu_tileir_loopgen.py` 明确 fail-closed（`TMA_LOOP_VERIFIED=False`；`supports`/`emit_tma_loop:1642`/`compile_loop` 默认拒绝；仅 `allow_unverified` 离线复现冻结字节）。 | **真机 FAIL**：P-L2a 2026-12-22 12:16 c 全零（1.241ms，健康正常）；`notes/xmnpu-p2-tma-loop-decision.md` 复核冻结。 | 可离线生成/对比冻结字节；`test_xmnpu_p2_tmaloop.py` 4 test_def（离线）。 | 阻断：TMA setup/cfg/f00/f10/循环体 TMA+sync/count0 语义未证；无 guard 通用模板；ABI slot 冲突（count@slot4 vs 3-desc C@slot4）。 |
| TileIR loop schema（IR 契约） | `tools/xmnpu_tileir_loop.py`（`xmnpu-tileir-loop-v1`，parse/validate/canonical/kernel key/plan_args/guard_contract；纯函数，fail-closed）。`notes/xmnpu-p2-tileir-loop.md`。 | 无（LOCAL-ONLY；`TMA_LOOP_V1_DEVICE_VERIFIED=False`）。 | `test_xmnpu_tileir_loop.py` 15/15 PASS（笔记）。 | 仅建模 `tma_loop_v1` 2-desc；`alu_loop_v1` 未在此 schema 建模；生成门闩未放开。 |
| 通用 Conv/GEMM/GAP 生成（legacy IR 片段） | `tools/xmnpu_convgen.py:208` `align/oc_pad`；`:417/425` mem 估算；`:471` `_plan_oc_chunks`；`:693` `_copy2d`；`:705` `_conv_node`；`:714` `conv_f16`（zero-pad/group/dwconv 零权重展开/行块+halo/stride/dilation/pad 组合的 f16 通用路径）；`:996` `estimate_gemm_f16`；`:1003` `gemm_f16`（MatMul/Gemm→1x1 conv，支持 trans_b/auto）；`:1034/1123` GAP classifier/ctx emit；`:1207/1263` `lower_gemm/lower_gap_classifier`。 | `notes/xmnpu-p2-gen-capability.md`：stock conv 模板 17/17 本地；M1 15 模型 plan 生成与历史真机记录（见 status §18/§20）。convgen 本地测试存在。 | `test_xmnpu_convgen.py`（def 0，脚本式）/conv_ops `--check-tpl 17/17`（笔记）。 | 仍走 stock conv 约束：f16、stride1/dilation1/group1/方核/对称 pad、OC≤511 且 512%OC==0、C%16 对齐等（`convgen` 内 guard/估算）；无通用 K-loop/GEMM TileIR 内核；性能未达 M2 的 70–80% 证据。 |
| reduce_anyd_v1（任意 D 行归约，图级组合） | `tools/xmnpu_reduce_anyd.py`（N0，GC+TileIR pointwise/reduce+copy2d/fill 组合；行带切分 `MAX_R_PER_NODE=7/BAND_ROWS=4`）；笔记 `notes/xmnpu-reduce-anyd.md`。 | **真机 8/8 PASS**（2026-12-22 18:37，含 rb2 R=600 修复后；boot_id 未变；`device_results/summary.json`/`verify.json` 逐字节一致）。旧 rb2 大 R 单 reduce 真机 FAIL 已冻结。 | 406/406 本地 PASS（笔记）；`test_xmnpu_reduce_anyd.py` 12 test_def。 | 方案 A 图级展开（节点多）；R>1 且 `stride_a>65535` 受 TMA u16 行跨度限制（E_STRIDE_U16）；guard 仅精确 SHA 入册（8 ELF，policy-waived），无通用 reduce_anyd 模板契约；非图内原生循环。 |
| Guard/预检（生成物准入） | `tools/xmnpu_guard.py:319+` TMA loop 失败 plan/ELF SHA 冻结；`:355` `TILE_REDUCE_MAX_DISPATCH=7`；`:413/613` `DEVICE_FAILED_ELF/PLAN_SHA256`；`:1068-1082` `aluLoopProbe` probe-only 入册；`:1105-1145` row_fallback wrapper 精确 SHA（证据映射/NOT RUN 标注）；`:1117+` reduce_anyd 精确 SHA；`:1729` `PLAN_TILE_REDUCE_DISPATCH`；`:3686` device-failed 硬拒绝。 | 体现真机门禁事实（probe-only / device-failed / exact-SHA）。 | preflight/guard 本地可跑（本次未跑长回归）。 | 精确 SHA 为主，通用模板少；TMA loop/row_fallback 通用化缺 guard 契约；policy waiver（ISA_CTRL_UNVERIFIED/ISA_SYNC_UNVERIFIED）仍多。 |

## 2) Gate M2 差距清单（对照路线图）

| M2 目标 | 现状 | 可离线推进 | 必须真机/用户决策/硬件语义 |
|---|---|---|---|
| 逐点/归约无需手写 | 逐点：TileIR v1/v2/v2b + row_fallback/宽行分 tile 已有；归约：512 行内 reduce + `reduce_anyd_v1` 组合覆盖任意 D（sum/mean/max/min,f16/f32）。 | 扩 dtype/shape 覆盖、把 row_fallback/宽行接入更稳的离线路径、补本地参考/guard 契约；reduce_anyd 与 lowering/TileIR 接口文档化。 | row_fallback GC wrapper 真机闭环；宽行>512 真机；新 ELF 入册仍需 guard2+设备窗口。 |
| GEMM/Transpose/通用 Conv 生成覆盖 | GEMM：仅经 `convgen.gemm_f16`/lowering 降为 1x1 conv（f16，受 stock conv 约束）；无生成式 K-loop GEMM。Transpose：layout_ops 展开（copy2d/gather），非 TileIR 原生内核。通用 Conv：`convgen` 支持 f16 通用几何+行块/halo/分 OC，但底层仍 stock conv 节点。 | 离线可做：GEMM/Conv 代码生成 IR 设计、静态展开原型（无 TMA loop）、更完整 shape/lowering 覆盖与本地数值对拍、性能模型/节点数估算。 | 真正 TMA-in-loop K-loop GEMM 需 B 描述符 box/stride/f00/f10/cfg 等硬件语义（AB2b）+ 单窗探针（需用户批准）；任何新微码真机 PASS 才能入册。 |
| 性能 ≥ 手写 70–80% | 无 M2 性能达标证据；convgen 明确“stride>1 全分辨率再采样/深度组 dense 展开，成本放大”（`conv_f16` 语义）。reduce_anyd 为图级组合，节点多。 | 离线可做节点/字节/MAC 统计、静态展开 vs 手写 plan 规模对比、瓶颈清单。 | 70–80% 性能结论必须真机计时（持锁、单次、可比负载）；不能离线宣称。 |
| TMA/ABI/AB2b 阻塞 | `tma_loop_v1` 冻结 FAIL；`tma_loop_v1/v2a/v3a` plan SHA 已入 `DEVICE_FAILED_PLAN_SHA256`（`guard.py:319-351,613-677`）；loop8 冻结；AB2b B box8 无三描述符样本（`notes/xmnpu-p2-tma-loop-decision.md`）。 | 离线：证据收敛、字段级未知项表、最小探针 D 设计稿/guard 审查清单（不生成 ELF）。 | 探针 D 上机需用户明确单窗批准；B box8 setup 字段来源必须可审计（不能猜）；新 ELF/plan 必须 guard 登记+preflight+单窗。 |

## 3) 3–5 个具体离线下一步（按价值/风险）

1. **（高价值/低风险）row_fallback GC 闭环“离线完备包”**  
   - 目标：把 GC wrapper（`guard.py:1105-1117` 三个 SHA）从“证据映射 only”推进到“可一键真机复核但默认不跑”的离线就绪状态。  
   - 文件/函数：`tools/xmnpu_tileir_ops.py`（`node_nodes/row_fallback`）、`tools/xmnpu_graph_compiler.py:988-1005`、`tools/xmnpu_guard.py`（仅审阅；不改）、`tools/test_xmnpu_tileir_rowfallback.py`；新增笔记/manifest 目录建议 `artifacts/xmnpu/p2rowfallback_gc/`（若需落盘则另任务）。  
   - 测试：本地 `test_xmnpu_tileir_rowfallback.py` + `test_xmnpu_p2_probes.py` + `run_local_tests.py`（26/26）。  
   - guard/入册：不新增 ELF 时不动；若重生 ELF，必须新 SHA+recipe+guard2 复核，不复用 device-failed/probe-only 身份。  
   - 验收：给出 GC wrapper 与 probe kernel-text/plan 的映射表、预检命令、单窗运行命令模板；不宣称 device PASS。风险：低（离线）。

2. **（高价值/中风险）`reduce_anyd` lowering/TileIR 后端对接设计+本地原型（不改生产默认）**  
   - 目标：让 `reduce_anyd_v1` 从独立脚本变成可被 lowering/compile 选用的离线路径（默认 off），服务真实模型 reduce 形状。  
   - 文件/函数：`tools/xmnpu_reduce_anyd.py`（`make_ir/validate/run_local/emit`）；`tools/xmnpu_lowering.py`（`_make_tile_backend`/`tile_backend` 钩子 :307-378, :3009, :8090）；`tools/xmnpu_tilegen.py`（TileBackend 协议方向）。  
   - 测试：`test_xmnpu_reduce_anyd.py --local-only`（406）、`test_xmnpu_lowering.py`/`test_xmnpu_compile.py` 定向新增（离线）；不跑真机。  
   - guard/入册：不改已入册 SHA；新形状会产新 ELF→必须 E_ALIGN/stride 限制检查+guard2 入册后才可真机。  
   - 验收：一条显式开关下的本地 e2e（ONNX/IR→plan 含 reduce_anyd 节点）与 bit-exact numpy 参考；默认路径 plan sha 不变。风险：中（易误触共享 lowering，需最小 hunk）。

3. **（中价值/中风险）静态 GEMM/MatMul 扩形（无 TMA loop，离线）**  
   - 目标：在不依赖 `tma_loop_v1` 的前提下，扩展 `convgen.gemm_f16/lower_gemm` 的可用形状/分块与诊断（K/N/Cpad/OC chunk），产出节点/字节/exec MAC 预算。  
   - 文件/函数：`tools/xmnpu_convgen.py:996-1075,1207-1263,471-560`；对照 `tools/xmnpu_lowering.py` Gemm/MatMul 降级路径。  
   - 测试：`test_xmnpu_convgen.py`、`test_xmnpu_lowering.py`、`test_xmnpu_gemm_conv.py`（本地）；固定种子 f16 容差声明。  
   - guard/入册：不变（沿用 stock conv ELF）。  
   - 验收：新增形状的本地 plan 生成+数值对拍+`estimate_conv_f16`/MAC 报告；明确“不达 M2 性能目标/不宣称真机”。风险：中（大 weight/大 plan）。

4. **（中价值/低风险）TMA loop/AB2b “离线证据包 + 探针 D 规格”冻结**  
   - 目标：把 AB2b 未决字段（f00/f10/cfg 低字段、B box8 setup、count 槽/3-desc 冲突）整理成可审查的单窗实验规格，不生成 ELF。  
   - 文件/函数：`notes/xmnpu-p2-tma-loop-decision.md`（已冻结结论）、`notes/xmnpu-p2-tmaloop.md`、`notes/xmnpu-p2-gemm-ab2b.md`、`tools/xmnpu_p2_gemm_ab2.py`（只读核对）、`tools/xmnpu_guard.py` 中 loop probe 条目。  
   - 测试：无设备；可做 `rg`/静态字段表一致性检查。  
   - guard/入册：明确“先有权威编码来源/用户批准单窗，才可生成 plan/ELF/入册”。  
   - 验收：一页字段-证据-未知项-最小探针 D 的 guard 审查清单；默认结论=不执行。风险：低（文档）。

5. **（低价值/高风险，暂缓）通用 TMA-loop 代码生成产品化**  
   - 目标：`tma_loop_v1` 修复后接入 loopgen/GC。**当前不建议启动实现**。  
   - 原因：P-L2a 真机 FAIL、AB2b 字段无样本、guard 无通用模板；贸然生成 ELF 违反红线。  
   - 验收前置：P-L2a/AB2b 最小探针真机 PASS + kc-guard2 模板+SHA 契约 + lead 单窗。

## 4) 过时/矛盾表述更正（证据）

| 过时/矛盾表述 | 证据 | 更正 |
|---|---|---|
| “任意 D reduce 尚未实现/只能 512” | `notes/xmnpu-reduce-anyd.md`（N0 已落地，360→406 本地 PASS，真机 8/8 PASS，行带 `MAX_R_PER_NODE=7`）；`tools/xmnpu_reduce_anyd.py`；`guard.py:1117+` 精确 SHA 入册。 | 已实现为 **reduce_anyd_v1 图级组合**（非原生循环内核）；仍受 `R>1 => stride_a<=65535`（E_STRIDE_U16）与 E_ALIGN/新 ELF 入册约束。 |
| “row_fallback 只是探针/未接 GC” | `xmnpu_graph_compiler.py:988` 已支持 `row_fallback=True` 逐行展开；但 `guard.py:1105-1117` 明确 GC wrapper “device evidence mapping only (GC wrapper NOT RUN)”。 | GC 代码已接入；**真机证据仅映射到 probe kernel 文本，wrapper 本体未单独上机**，不能写成 GC wrapper 真机 PASS。 |
| “TileGen 已接入 lowering/tile_backend” | `xmnpu_tilegen.py` 头部声明 sandbox、不接入现有工具；`xmnpu_lowering.py:348-378` 仅识别 `tileir`/对象，不识别 `tilegen`。 | TileGen 仍是离线沙箱；生产 lowering 的 tile backend 选项是 `tileir`（且默认 off）。 |
| “TMA loop 可继续试跑修小问题” | `notes/xmnpu-p2-tma-loop-decision.md`：loop8 冻结，P-L2a c 全零 FAIL，AB2b 无 B box8 三描述符样本；`xmnpu_tileir_loopgen.py`/`xmnpu_tileir_loop.py` fail-closed；`guard.py:319-351` 失败 plan SHA 冻结。 | 不可“再试一次”；需先补可审计字段/最小探针规格并获用户单窗批准。 |
| “GEMM 已有通用生成式内核” | `xmnpu_convgen.py:1003-1034` `gemm_f16` 实际降为 1x1 conv（`conv_f16`）；受 stock conv 限制（f16/OC 对齐/几何约束）。 | 现状是 **GEMM→1x1 conv lowering**，不是 M2 要求的通用生成式 GEMM（K-loop/分块/TMA）。 |

## 5) 不确定/需实测项（本次未确认）

- 未执行 `run_local_tests.py`/长回归/任何设备命令；“26/26 QA、406/406 reduce_anyd、真机 8/8”等均来自仓库内笔记与结果文件，不是本次复跑证据。
- 未确认当前 main 相对本 worktree 的后续提交是否改变 guard/convgen/lowering 行为（本 worktree 基线 `260e716`）。
- 任何性能数字（≥70–80%）缺真机对比；任何新 ELF/plan 的 device PASS 均缺本次实测。
