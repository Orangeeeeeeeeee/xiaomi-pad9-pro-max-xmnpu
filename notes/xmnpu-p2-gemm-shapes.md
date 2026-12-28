# P2 静态 f16 GEMM/MatMul 扩形、诊断与预算（审计 §3.3 落地）

- 工作区：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ds_p2_gemm_shapes`，分支 `ds/p2-gemm-shapes`，基线 `260e716`。
- 范围：仅主机/离线（无设备、无 adb/su/NPU）；不新增/重编需入册 ELF、不改 guard SHA/preflight、不改 README/toolchain/acceptance/SDK 同步文件；不 push。
- 依据：`ice_p2_codegen_audit/notes/xmnpu-p2-codegen-audit.md` §1/§2/§3.3/§4/§5，以及 `tools/xmnpu_convgen.py`、`tools/xmnpu_lowering.py` 现状。

## 1. 结论摘要

在不新增生成式内核、不新增 ELF、不修改 guard 阈值/入册、不改变默认行为语义的前提下，落地了一批安全的静态 f16 GEMM/MatMul 扩形：

1. **诊断/限额公开化**：新增 `gemm_f16_limits()`（`tools/xmnpu_convgen.py:1063`），显式给出静态 K/N 接受域及 OC 块策略；lowering 诊断改为带 `GEMM [M=..,K=..,N=..]` 上下文、`0x80000` 与限额提示（`_gemm_wrap_error`，`tools/xmnpu_convgen.py:1098`）。
2. **OC 分块策略可选**：`_plan_oc_chunks`（`tools/xmnpu_convgen.py:481`）新增 `balanced` 策略（默认仍 `greedy`，字节一致）；`balanced` 在溢出时枚举 16 对齐块宽、最小化 conv 节点总数。128×1280×1000 GEMM 的 conv 节点 672→234、scratch 26.8MB→21.6MB（权重/执行 MAC 不变）。
3. **rank-2 M>1 溢出形状落到既有 convgen 行/OC 分块**：`_lower_gemm`（`tools/xmnpu_lowering.py:6841`，分支 7148）在 stock 1×1 conv 放不下且 M>1 时，改走 `lower_gemm(rows=True, oc_chunk_policy="balanced")`，把 `[M,C_pad]` 按行带 + OC 块切分（不再要求先降成 MR=1）；M==1 仍保持旧 flatten 路径，默认语义不变。
4. **批量 MatMul 的 per-batch 溢出**：`_lower_matmul_batch`（`tools/xmnpu_lowering.py:7190`）在 stock conv 放不下单 batch 时改走 convgen `rows=True, oc_chunk_policy="balanced"`（保留 shared B / per-batch rank-3 B 语义），仍无新内核。
5. **安全支持域（lowering 路径）**：任意 `M≥1`、任意 `N≥1`、任意 `1≤K≤8176`（lowering 以 `OC_pad=align16(N)`、`C_pad=align16(K)` 归一化）；**K≥8177 一律清晰拒绝**（`K=8177..8191` 使 `C_pad=align16(K)=8192`，最小 16 通道 OC 块下 `p5+p6+p7` 仍 ≥0x80000；`K≥8192` 同理）。越过 8176 需要 split-K/partial-sum，属新内核/新 ELF，本次明确不做、未半实现。独立 `gemm_f16`/`estimate_gemm_f16` 的 N≤8 时可允到 K=15392/14544/13088/10896（见 `gemm_f16_limits()`），但 lowering 物理布局 `OC_pad=align16(N)` 下上限为 8176（`M=1` 与 `M>1` 相同）。
6. **预算工具**：`tools/xmnpu_p2_gemm_budget.py` 给出固定种子、典型形状表的节点数/plan 字节/权重字节/scratch/MAC（true 与 exec）估算，并与实际 `lower_graph(f16)`→`compile_graph` 生成 plan 对照；报告见 `notes/xmnpu-p2-gemm-budget-report.md`。

## 2. 形状/对齐/OC 分块支持域与诊断

### 2.1 拓扑与对齐

- lowering 把 rank-2 GEMM `A[M,K]×B[K,N]` 归一化为物理 `[M,C_pad]`，经 1×1 conv 表达：`H=M, W=1(物理宽填充至 16), C=C_pad, OC=OC_pad`，`OC_pad=align16(N)`，`C_pad=align16(K)`。
- stock conv 路径（`_stock_conv_fits`，未修改）：仅当单节点 `p5+p6+p7<0x80000` 且 1×1、C/OC 16 对齐时启用；单 conv 节点，权重内嵌 `w_hex`。
- convgen 路径：`_plan_oc_chunks` 在 `OC_pad` 内按 16 对齐块切分（必要时再按输出行带 `_plan_row_chunks` 切分），每块一个 conv 节点；`exec_macs = M*16*C_pad*OC_pad`（宽度 1→16 填充导致约 16× 逻辑 MAC，属 1×1 conv 映射固有开销）。
- 诊断：当最小支持块（1 行 × 16 通道 OC）仍 `p5+p6+p7≥0x80000` 时抛 `ConvGenError`，lowering 包装为 `E_LOWERING`，消息形如：
  - `GEMM [M=2,K=10000,N=3] (lowering layout OC_pad=16, C_pad=10000) not representable by the stock 1x1-conv smem budget: ... p5=320000 p6=512 p7=320000 (sum=640512) ...; full-OC error: ...`
  - 并给出 `gemm_f16_limits()` 各 N 档的静态 K 上限提示与 `gemm_f16_limits` 提示。
- 边界：`estimate_conv_f16(1,1,K,N,1,1,OC_pad=align16(N))` 在 `K=8176` 接受、`K=8177`/`8192` 拒绝（任意 `N`，lowering 路径同理）。
- 典型可用形状（balanced，实测通过）：`(M,K,N)` = `(1,16,4)`、`(4,64,32)`（stock 路径）；`(8,1024,256)`、`(32,512,512)`、`(64,1024,1000)`、`(128,1280,1000)`、`(4,4096,64)`、`(2,8000,16)`（convgen 行/OC 分块）；批量 `B=2,M=4,K=1024,N=256`（shared B 与 per-batch B [B,K,N] 均通过）。
- 拒绝形状（清晰诊断）：`(2,10000,3)`、`(2,8192,16)`。

### 2.2 OC 分块策略

- `_plan_oc_chunks(g, policy)` 的 `policy ∈ {"greedy","balanced"}`（非法值 raise：`oc_chunk_policy must be one of ('greedy', 'balanced'), got ...`）。
- `greedy`（默认）：保持重构前逐块贪心逻辑（`_oc_plan_for_width`，`tools/xmnpu_convgen.py:475`），保证 `estimate_conv_f16`/`conv_f16`/`gemm_f16` 默认调用字节一致。
- `balanced`：仅用于溢出路径，枚举 16..`OC_pad-16` 的候选宽度，要求 1 行可容纳（`_conv_mem_ok(1,...,16,K)`），按 `(总 conv 节点数, OC 块数, -块宽)` 择优；显式传入 `oc_chunk_policy="greedy"` 可保留旧 plan。
- `gemm_f16(..., oc_chunk_policy="balanced")` 在 lowering 的 M>1 溢出与批量溢出分支启用；权重/逻辑 MAC 与策略无关，只减少块数、scratch 与 plan 节点。

## 3. 代码改动

- `tools/xmnpu_convgen.py`（+247/−42 行级别）：
  - `_OC_CHUNK_POLICIES = ("greedy", "balanced")`（:472）、`_oc_plan_for_width`（:475）、`_plan_oc_chunks(g, policy="greedy")`（:481）。
  - `estimate_conv_f16(..., oc_chunk_policy="greedy")`（:706）、`conv_f16(..., oc_chunk_policy="greedy")`（:768）仅新增 kw-only 参数并写入 `g["oc_chunk_policy"]`。
  - `_gemm_max_cpad`（:1052）、`gemm_f16_limits()`（:1063）、`_gemm_wrap_error(..., oc_pad_override=None)`（:1098，增加限额提示、允许 lowering 传物理 `OC_pad`）、`estimate_gemm_f16(..., oc_chunk_policy="greedy", **limits)`（:1133）、`gemm_f16(..., oc_chunk_policy="greedy")`（:1153）。
  - `lower_gemm(..., rows=False)`（:1365）：`rows=True` 强制行布局 + `OC_pad=align16(N)` + conv_f16 生成，异常经 `_gemm_wrap_error(..., oc_pad_override=align16(N))`。
- `tools/xmnpu_lowering.py`：
  - `_lower_gemm`（:6841）：M>1 溢出时 `cgen_kw = {"rows": True, "oc_chunk_policy": "balanced"}`（:7148）；M==1 保持 `{"H":1,"W":1}`（:7150）；convgen 不可用/仍失败时保留 `E_LOWERING`+hint（:7086-7090 附近）。
  - `_lower_matmul_batch`（:7190）：per-batch 溢出走 convgen `rows=True, oc_chunk_policy="balanced"`；rank-3 B（per-batch 或 B_b==1 broadcast）与 rank-2 B 路径兼容；无 cgen 的 hint 更新为 `"provide tools/xmnpu_convgen.py or reduce per-batch M/K/N"`（:7390）。
- 新增：
  - `tools/xmnpu_p2_gemm_budget.py`（355 行）：`--shape M K N`、`--table`、`--policy greedy|balanced`、`--seed`、`--no-measure`、`--json`、`--out`；`--table --out notes/xmnpu-p2-gemm-budget-report.md` 可重现报告。
  - `tools/test_xmnpu_gemm_chunking.py`（512+ 行，67 项 PASS）：限额/策略/诊断/数值/批量/budget 交叉校验；独立 numpy fp64 显式 k 升序累加参考，f16 输入/权重落盘前强制 `np.float16`；容差 `ATOL=RTOL=2e-2`（实测最坏 max_abs=0.002172，见 §5）。
  - `notes/xmnpu-p2-gemm-budget-report.md`：固定种子的静态预算表 + 诊断示例。
- 未改：guard 阈值/waiver、preflight 入册、README/toolchain/acceptance/SDK、内核库/ELF；未改 `gemm_f16` 默认路径、`_stock_conv_fits`、`estimate_conv_f16` 默认输出字段语义。

## 4. 预算工具与实测对照（节选，完整表见报告）

口径：`estimate = estimate_conv_f16(H=M,W=1,C=K,OC=N,KH=KW=1,OC_pad=align16(N))`（lowering 物理布局，无需建模型）；`actual = MatMul ONNX → import_onnx → lower_graph(precision="f16") → compile_graph`；plan nodes/bytes 为编译后 plan 的展开节点数与 UTF-8 字节数；IR nodes est 对 stock conv 为 1，对 convgen 为 `plan_nodes_est`（保守上界，实测 ≤ est）；weight 为 padding 后估计 vs 实际权重字节（IR `hex:` 常数 + conv 节点内嵌 `w_hex`）；exec MACs = `M*16*C_pad*OC_pad`。

| M,K,N | 路径 | OC chunks | row bands | conv nodes | IR est/act | plan nodes | plan bytes | weight est/act B | scratch B | true/exec MACs | expansion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,16,4 | stock | 1 (16) | 1 | 1 | 1/1 | 1 | 1073 | 512/512* | 1568 | 64/4096 | 64.0 |
| 4,64,32 | stock | 1 (32) | 1 | 1 | 1/1 | 1 | 1076 | 4096/4096* | 16640 | 8192/131072 | 16.0 |
| 8,1024,256 | convgen | 2 (176,80) | 3 | 3 | 11/10 | 73 | 36223 | 524288/524288 | 1183744 | 2097152/33554432 | 16.0 |
| 32,512,512 | convgen | 2 (304,208) | 7 | 7 | 24/23 | 128 | 65017 | 524288/524288 | 3178496 | 8388608/134217728 | 16.0 |
| 64,1024,1000 | convgen | 9×112 | 72 | 72 | 155/154 | 404 | 238749 | 2064384/2064384 | 10516480 | 65536000/1056964608 | 16.1 |
| 128,1280,1000 | convgen | 9×112 | 234 | 234 | 497/496 | 1513 | 881070 | 2580480/2580480 | 21581824 | 163840000/2642411520 | 16.1 |
| 4,4096,64 | convgen | 2×32 | 8 | 8 | 23/22 | 537 | 264388 | 524288/524288 | 1589760 | 1048576/16777216 | 16.0 |
| 2,8000,16 | convgen | 1×16 | 2 | 2 | 9/8 | 521 | 257254 | 256000/256000 | 1282112 | 256000/4096000 | 16.0 |
| 2,10000,3 | REJECTED | - | - | - | - | - | - | - | - | - | - |
| 2,8192,16 | REJECTED | - | - | - | - | - | - | - | - | - | - |

`*` 表示权重内嵌在 stock conv 节点（无 hex 输入）；plan bytes 随节点/边缘展开线性上升，不能与逻辑权重直接比较。以上均为静态估算/生成侧数据，**不构成性能或真机达标声明**；执行 MAC 膨胀约 16–16.1× 是 1×1 conv 宽度对齐映射的固有开销。

## 5. 测试与结果

运行环境：`tools/mlvenv/bin/python`，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_ds_p2_gemm_shapes`，仅主机离线。f16 容差：输入/权重先落 `np.float16`，参考按 fp32 输出、fp64 显式 k 升序累加，判据 `max_abs ≤ ATOL + RTOL*max|ref|`，`ATOL=RTOL=2e-2`（与既有 GEMM/M>1 测试一致；不与 ULP 绑定）。

| 命令 | 结果 |
|---|---|
| `py_compile tools/xmnpu_convgen.py tools/xmnpu_lowering.py tools/xmnpu_p2_gemm_budget.py tools/test_xmnpu_gemm_chunking.py` | OK |
| `tools/mlvenv/bin/python tools/test_xmnpu_convgen.py` | `RESULT 43/43 tests passed` |
| `tools/mlvenv/bin/python tools/test_xmnpu_gemm_chunking.py`（新增） | `SUMMARY: PASS=67 FAIL=0`；数值最坏 `max_abs=0.002172` |
| `tools/mlvenv/bin/python tools/test_xmnpu_onnx_gemm_rank2_m.py` | `46 passed, 0 failed` |
| `tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_rank2_m.py` | `24 passed, 0 failed` |
| `tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_batch.py` | `19 passed, 0 failed` |
| `tools/mlvenv/bin/python tools/test_xmnpu_onnx_gemm_transa.py` | `63 passed, 0 failed` |
| `tools/mlvenv/bin/python tools/test_xmnpu_onnx_gemm_transa_dynamic.py` | `23 passed, 0 failed` |
| `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py` | `SUMMARY 311 passed, 0 failed` |
| `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_budget.py --table --out notes/xmnpu-p2-gemm-budget-report.md` | rc=0，10 形状含 2 个拒绝项 |

- `tools/test_xmnpu_gemm_conv.py` 不存在，未运行（任务要求“存在则读”）。
- `test_xmnpu_lowering.py` 需要主仓只读夹具：临时只读 symlink `models/prepared -> 主仓/models/prepared` 与 `models/golden/mnist.npz -> 主仓/models/golden/mnist.npz`，跑完已删除（`models/` 下无遗留；`git status` 仅列本任务改动/新增文件）。
- 新增测试关键断言：`gemm_f16_limits()` 对 N=1/2/3/4/5/8/9/16/100 接受最大 K、拒绝 K+16；lowering 布局 N=3/8/16 在 K=8176 接受、8177/8192 拒绝（`estimate_conv_f16` 级）且 lowering 诊断消息含 `GEMM [M=..`、`0x80000`、`gemm_f16_limits`；默认 `greedy` 与显式一致，`balanced` 在 128×1280×1000 把 conv 节点 672→234 且权重/执行 MAC 不变、scratch 更低；数值形状包括 (8,1024,256)（3 conv，OC {176×2,80}，bands {2,1}）、(4,4096,64)（8 conv）、(2,8000,16)（2 conv）、Gemm transB=1+bias、stock 控制 (4,64,32)，以及批 MatMul B=2,M=4,K=1024,N=256 的 shared-B 与 per-batch rank-3 B。
- 预算工具交叉：预算工具的 `ir_nodes` 对 stock 为 1、对 convgen 为 9/10/22/23 等并与编译器实际节点数吻合（≤ est）；`weight_embedded_bytes` 检出 stock 路径内嵌权重；拒绝形状与 lowering 诊断一致。

## 6. 限制 / 不做 / 阻塞

- **未做**：K≥8177（任意 N/M，lowering 路径）与需要 split-K/partial-sum 的形状；`OC_pad` 非 16 对齐的 N（物理通路仍要求 16 对齐）；非 f16 dtype；rank-2 `transA=1` 的 M>1 新分块（仍由现有 materialize 路径处理/既有测试）；动态 shape。
- **阻塞性依赖（未半实现）**：K≥8192 的 GEMM 或更紧的 N 对齐需要新 conv 变体/生成式内核/新 ELF 或 ABI 改动；本次按约束不新增内核、不改 preflight 入册与 guard SHA，故保持清晰拒绝。
- **性能**：exec MACs 约 16–16.1× 逻辑 MAC、plan 字节随分块增加，这些是静态代价，未做任何 ≥70–80% 性能或真机达标宣称。
- **设备**：未触设备、未跑真机；仅主机离线测试通过。
- 批量 MatMul 只验证了 B=2,M=4,K=1024,N=256 的 shared B 与 per-batch rank-3 B；未扩展到更多 B/转置变体。
- 主仓夹具仅以只读 symlink 临时引用，未修改主仓/其他 worktree。

## 7. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ds_p2_gemm_shapes"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_ds_p2_gemm_shapes"
PY=tools/mlvenv/bin/python
$PY -m py_compile tools/xmnpu_convgen.py tools/xmnpu_lowering.py tools/xmnpu_p2_gemm_budget.py tools/test_xmnpu_gemm_chunking.py
$PY tools/test_xmnpu_convgen.py
$PY tools/test_xmnpu_gemm_chunking.py
$PY tools/xmnpu_p2_gemm_budget.py --table --out notes/xmnpu-p2-gemm-budget-report.md
# 主仓只读夹具（已清理，复现时临时创建）：
ln -s "/vol1/1000/DeepSeek 工作区/小米Pad项目/models/prepared" models/prepared
ln -s "/vol1/1000/DeepSeek 工作区/小米Pad项目/models/golden/mnist.npz" models/golden/mnist.npz
$PY tools/test_xmnpu_lowering.py
rm -f models/prepared models/golden/mnist.npz
```
