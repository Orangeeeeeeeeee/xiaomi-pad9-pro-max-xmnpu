# P1 — rank-3 NCL [N,C,L] f16 Pad 主机 lowering

> 任务：P1 rank-3 NCL `[N,C,L]` f16 Pad 主机 lowering（仅主机/离线，未设备验证）。
> 分支 `qwen/pad1d`，基线 `eb08fcf`（Round89）。工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_pad1d`。
> 改动文件：`tools/xmnpu_lowering.py`（+105/−5）；新增 `tools/test_xmnpu_onnx_pad1d.py`、本笔记。
> **未改** guard/preflight/阈值/默认行为、xmnpu_ir/importer、README/toolchain/acceptance/SDK 同步文档；无新 ELF/kernel/runtime/plan ABI。

## 1. 语义与支持范围

rank-3 NCL 输入/输出 `[N,C,L]`、f16、静态 shape。`pads` 为长度 6 的 `[n0,c0,l0,n1,c1,l1]`（**NCL 顺序**，非 NLC），支持 N/C/L 两侧常量 0 填充（`constant_value=0`）。输出仍为 NCL：逻辑 shape `[N,C,L']`，物理 NHWC `[N,1,L',Cp']`，并正确保持 ncl1d lifted-ready 元数据，使下游 Conv1d/Pool1d/Activation/BN1d 与图输出（Stage C pack/unpack）工作。

### 布局判定（关键设计）
`_lower_pad`（`tools/xmnpu_lowering.py:3999`）在解析 pads 前 peek 输入 ready entry（`tools/xmnpu_lowering.py:4039`）：
```python
ncl1d_in = bool(r_peek is not None and r_peek.get("ncl1d")
                and r_peek.get("rank") == 4 and r_peek.get("H") == 1)
```
- `ncl1d_in` 为真 → rank-3 输入按 **NCL 顺序** 解析 pads `[n0,c0,l0,n1,c1,l1]`；
- 否则 → 沿用既有 **NLC 顺序** `[l0,n0,c0,l1,n1,c1]`（rank-2 NC / rank-3 NLC / rank-4 NCHW 行为不变）。

ncl1d ready entry 结构（`tools/xmnpu_lowering.py:498` graph-input lift、`:2694` Add/Sub/Mul 校验）：`rank=4, N=batch, H=1, W=L, C=channels, Cp=aligned(C,16), ncl1d=True, ncl_logical_shape=(N,C,L)`。即 NCL `[N,C,L]` 被 lift 为 NHWC `[N,1,L,Cp]`，`W` 承载 L。

### rank-3 NCL 分支（`tools/xmnpu_lowering.py:4151`）
输入校验 `r["N"]==N and r["W"]==L and r["C"]==C`（修复了原 tuple `(N,C,L)` 的顺序 bug——`r["W"]` 是 L、`r["C"]` 是 C）。
- **常量 0**：`copy2d` 语义——无 C pad 时逐行拷 `Cp` 行；有 C pad 时从输入 C 通道拷到 `pc0` 偏移、`Cp_out` 重对齐（如 C=16→Cp_in=16，C=18→Cp_out=32）。
- **reflect（仅 L 轴）**：`XOPS.pad_reflect(N,1,L,Cp, pt=0, pl=pl0, pb=0, pr=pl1)`；N/C 轴 pad 或 `pl0/pl1 >= L` 一律 `E_LOWERING` fail-closed。
- 输出 entry：`rank=4, N, H=1, W=L', C=C, Cp=Cp_out, ncl1d=True, ncl_logical_shape=(N,C,L')`，保持 lifted-ready 元数据。

### buffer sizing 修复（`tools/xmnpu_lowering.py:6810-6813`）
rank-3 ncl1d 输出节点字节数按**物理** NHWC 计：`nb *= N * W * Cp`（而非 `shape[0]*shape[1]*Cp`），避免 C 重对齐时 buffer 欠配。

## 2. fail-closed（清晰错误码，不静默截断/错布局）

| 场景 | 行为 |
|---|---|
| `mode="edge"`（rank-3 NCL，N/C pad ≠ 0） | `E_LOWERING`（L 轴 edge 见 §7，已支持） |
| `constant_value != 0`（rank-3 NCL，N/C pad ≠ 0） | `E_LOWERING`（L 轴 nonzero 见 §7，已支持） |
| `mode="edge"` / `constant_value != 0`（rank-4 NCHW / rank-3 NLC / rank-2 NC） | `E_LOWERING`（行为不变） |
| 负 pads | `E_ATTR_VALUE`（importer 拦截） |
| rank-5 | `E_LOWERING` |
| f64 / 动态 shape | fail-closed（dtype/shape 校验） |
| reflect 且 N/C 轴 pad ≠ 0 | `E_LOWERING` |
| reflect 且 `pl0/pl1 >= L` | `E_LOWERING` |

rank-2 NC / rank-3 NLC / rank-4 NCHW Pad 既有行为**未改变**（pads 顺序、校验、copy2d 路径均保留）。rank-3 NCL 的 `mode="edge"` 与 `constant_value!=0`（仅 L 轴、N/C pad=0）在 Q13 中扩展支持，见 §7。

## 3. 测试（`tools/test_xmnpu_onnx_pad1d.py`，自包含）

独立 numpy fp32 参考（`ref_conv1d/ref_pad/ref_relu/ref_maxpool1d/ref_avgpool1d/ref_bn1d`）+ GC IR interpret 对拍。`lower_and_run` 用 `pack_input` staging 并对物理 buffer 做 bitwise 断言；`chain_case` 用 `make()` 一次生成数组共享给 model 与 ref（避免 rng 不一致）。

覆盖：**65 passed, 0 failed**。
- N=1/2；C 对齐(16)/非对齐(3)；L 偶数/奇数；L 双侧非对称 pad；N pad；C pad（含 Cp 重对齐 16→32）；constant 0。
- 链：Conv1d→Pad→Conv1d / →Relu / →MaxPool1d / →AveragePool1d / →BN1d。
- reflect-L 正例（仅 L 轴）。
- 负例：edge / nonzero const / 负 pads / rank5 / f64，断言错误码。

**f16 容差**：全部用例最大绝对误差 **0.011920**（atol 2e-2；Cp 重对齐用例放宽至 3e-2）。

## 4. 回归（仅主机，`tools/mlvenv/bin/python`，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_pad1d`）

| 套件 | 结果 |
|---|---|
| lowering | 311/311 |
| ncl1d_act | 23/23 |
| bn1d | 41/41 |
| gmp1d | 76/76 |
| globalmaxpool | 86/86 |
| pool1d | 144/144 |
| gap1d | 111/111（max_abs_err 0.000464） |
| io_ncl1d | 52/52 |
| IR | 36/36 |
| conv1d / conv1d_batch | 13/13、19/19 |
| convtranspose1d / _batch | 30/30、35/35 |
| py_compile | OK |

注：lowering 与 IR 套件依赖 `models/prepared/`（gitignore）——本工作树需从主仓拷贝 `mnist.onnx`/`mnist.npz`（lowering）及全部 prepared 模型（IR 的 `test_real_models_prepared` 要求 ≥15 模型），均为测试运行产物、不入库。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_pad1d"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_pad1d"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_pad1d.py   # 65 passed, 0 failed
```

## 6. 限制 / 阻塞

- **仅主机/离线**：未做真机（设备）验证；无新 ELF/kernel/runtime/plan ABI；未改 guard/preflight/阈值。
- `constant_value≠0`、`mode="edge"`、rank-5、f64、动态 shape、NLC↔NCL 混用均 fail-closed（非支持）。
- reflect 仅支持 L 轴；N/C 轴 reflect 不支持。
- N>4096 时 C pad 的 copy2d 节点数受图节点上限约束（极端大 C 场景未覆盖）。
- 待集成轮：文档/README/toolchain/acceptance/SDK 同步、真机验证由 lead 安排。

## 7. Q13 扩展：rank-3 NCL `mode="edge"` 与 `constant_value!=0`（仅 L 轴）

> 任务 Q13：在 §1 的 rank-3 NCL f16 Pad 基础上，扩展 **`mode="edge"`**（两端复制首/尾行）与 **`mode="constant"` 且 `constant_value!=0`**（标量 f16 常量填充）。分支 `qwen/pad-edge-const @93e4195`，工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_pad_edge_const`。改动文件：`tools/xmnpu_lowering.py`（`_lower_pad` rank-3 ncl1d 分支）、`tools/test_xmnpu_onnx_pad1d.py`（负例改用 N/C pad）、新增 `tools/test_xmnpu_onnx_pad1d_modes.py`、本笔记 §7。**未改** importer/IR/guard/preflight/默认行为/ELF/kernel/runtime/plan ABI；无新内核。

### 7.1 语义与支持范围

仅 **rank-3 NCL、f16、静态、N≥1/C≥1/L≥1、pads 为 L 轴**（6 元素 `[n0,c0,l0,n1,c1,l1]` 中 N/C 前后 pad 必须为 0）、正 pad。输出仍为 NCL：逻辑 `[N,C,L']`，物理 NHWC `[N,1,L',Cp']`，保持 ncl1d lifted-ready 元数据，下游 Conv1d/Pool1d/Activation/BN1d 与图输出 IO 正常。

- **`mode="edge"`**（`tools/xmnpu_lowering.py` rank-3 ncl1d 分支）：用 `gather` + 逐 batch `copy2d` 复制首/尾有效行。`edge_idx = concat([zeros(pl0), arange(L), full(pl1, L-1)])`（`"<i4"`），按 band（`_EDGE_K_MAX=32` 行/band）分块 gather 到 `self._scratch("pad_edge_%s_%d"%(out,oy0))`，再逐 batch `copy2d` 到输出。前端 pad 复制首个有效行（L 位置 `l0`），后端 pad 复制末个有效行（L 位置 `OL-l1-1`）。
- **`constant_value!=0`**（同分支）：`cvf = float(constant_value)`（importer 已校验标量 + dtype 匹配）。valid 区逐 batch `copy2d`（`rows=L, copy=Cp`）；fill 区用 `self._materialize_scalar(cvf, max(pl0,pl1)*C)` 生成全 f16 常量缓冲，前端 `copy2d rows=pl0 copy=C dst_row=Cp_out dst_off=n*OL*Cp_out`、后端 `dst_off=(n*OL+OL-pl1)*Cp_out`。**逐 batch** 计算 rows（修复了早期整批 rows 的几何 bug）。`cvf==0` 走原 zero 路径（语义/字节不变）。

### 7.2 fail-closed（清晰错误码，不静默截断/错布局）

| 场景 | 行为 |
|---|---|
| edge / nonzero 带 N/C pad（rank-3 NCL） | `E_LOWERING` |
| edge / nonzero（rank-4 NCHW / rank-3 NLC / rank-2 NC） | `E_LOWERING`（行为不变） |
| edge 节点超限：`N>60000` 或 `bands*(N+1)>4096` | `E_LOWERING` |
| nonzero pad 超限：`N>4096` 或 `pl0+pl1>65535` | `E_LOWERING` |
| `constant_value` 多元素 | `E_SHAPE_INFER`（importer 拦截） |
| `constant_value` f64 dtype 不匹配 | `E_DTYPE`（importer 拦截） |
| 负 pads | `E_ATTR_VALUE`（importer 拦截） |

上限设计目的：避免无界 copy2d/gather 节点（图节点上限约束）。超限即结构化 `E_LOWERING`，不静默忽略/截断。

### 7.3 测试（`tools/test_xmnpu_onnx_pad1d_modes.py`，自包含，**120 passed, 0 failed**）

复用 `test_xmnpu_onnx_pad1d` 的 numpy 参考与 staging/interpret helper；独立 `ref_pad_mode`（edge→`np.pad` edge；constant→`constant_values=cv`）。随机种子用 `zlib.crc32(name)` 固定（跨进程可复现，不依赖 PYTHONHASHSEED）。`exact_pad=True` 用例额外逐位校验 pad 区（edge 前端==`got[:,:,l0]`、后端==`got[:,:,OL-l1-1]`；nonzero pad 区==`cv`，容差 `EXACT=1e-6`）。

覆盖：
- **edge 正例**：单侧前/后 pad、双侧非对称、pad=0 回归、C=5/8/16/17（对齐/非对齐）、L=1/3/7、N=2。
- **nonzero 正例**：cv=+1.5/-2.0/0（回归）、正负非对称 pad、N=2、仅前/仅后 pad。
- **链式**：Conv1d→Pad→Relu（edge）、Conv1d→Pad→Add（nonzero）、Conv1d→Pad→BN1d（nonzero），图输出 IO NCL/NHWC。
- **ONNX ReferenceEvaluator 交叉验证**（静态 shape，edge/nonzero 各一，`HAS_REF` 守卫）。
- **负例 fail-closed**（断言错误码）：edge/nonzero N/C pad（NCL）、rank4 edge/nonzero、NLC edge/nonzero、rank2 edge、rank5、f64、负 pads、cv 多元素、cv f64 dtype、edge 超限、nonzero 超限。

**f16 容差**：全部用例最大绝对误差 **0.009470**（atol 2e-2，种子固定可复现）；纯 pad 区（edge 复制 / nonzero 常量填充）逐位 **0 误差**（maxdev 0.00e+00）。`test_xmnpu_onnx_pad1d.py` 回归 **65/65**（负例 edge/nonzero 改用 N/C pad，仍断言 `E_LOWERING`）。

### 7.4 回归（仅主机，`tools/mlvenv/bin/python`，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_pad_edge`）

| 套件 | 结果 |
|---|---|
| pad1d_modes（新） | 120/120 |
| pad1d | 65/65 |
| lowering | 311/311 |
| IR | 36/36 |
| conv1d | 13/13 |
| bn1d | 41/41 |
| p1_lowering_extra | 65/65 |
| py_compile | OK |

注：lowering 与 IR 套件依赖 `models/prepared/`（gitignore）与 `models/golden/*.npz`——本工作树从主仓临时只读 symlink，跑后删除（不入库）。

### 7.5 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_pad_edge_const"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_pad_edge"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_pad1d_modes.py   # 120 passed, 0 failed
tools/mlvenv/bin/python tools/test_xmnpu_onnx_pad1d.py          # 65 passed, 0 failed
```

### 7.6 限制 / 未做项

- **仅主机/离线**：未做真机（设备）验证；无新 ELF/kernel/runtime/plan ABI；未改 guard/preflight/阈值/默认行为。
- 仅 rank-3 NCL、L 轴、正 pad、N/C pad=0；edge/nonzero 带 N/C pad、rank-4/NLC/rank-2 的 edge/nonzero 均 fail-closed。
- N/C padding 的 edge/nonzero 未支持（fail-closed）；reflect 仍仅 L 轴、仅 constant 0 语义。
- edge/nonzero 受图节点上限约束（edge `bands*(N+1)≤4096`、nonzero `pl0+pl1≤65535`），极端大 N/pad 场景 fail-closed。
- 待集成轮：文档/README/toolchain/acceptance/SDK 同步、真机验证由 lead 安排。

_最后更新：2026-12-28（Q13 rank-3 NCL Pad 扩展 mode=edge 与 constant_value!=0，仅 L 轴；pad1d_modes 120/120、pad1d 65/65、回归全绿；仅主机/离线，未设备验证）。_

## 8. 集成注（Round 106，2026-12-28，`flash/integrate-r106`）

- 集成：Round 106 在 main `74ab676`（Round 105 校准提交）上**仅 cherry-pick** `qwen/pad-edge-const @ 80785a3`（父 `93e4195` = Round 104 校准提交，已在 main；1 commit，4 files +666/-29）→ worktree 提交 `09f192f`；**无冲突**自动合并；diff vs `74ab676` 恰 **4 files +666/-29**（`tools/xmnpu_lowering.py` +90/-18、`tools/test_xmnpu_onnx_pad1d.py` +9/-7、新建 `tools/test_xmnpu_onnx_pad1d_modes.py` 492 行（120 项）、`notes/xmnpu-p1-pad1d.md` +75/-4）；保留 R104/R105（ReduceMean/Sum/Max/Min/Prod rank-3 NCL）与既有 rank-4/NLC/rank-2 Pad 行为；`LOWERING_OPS` 49、IR registry 87 不变；无新 ELF/kernel/runtime/plan ABI/guard/preflight/阈值/默认行为改动。
- 回归（全绿，TMPDIR `.tmp_flash_r106`，30 测试脚本 + py_compile + QA 26/26）：pad1d_modes 120/120、pad1d 65/65、lowering 311/311、IR 36/36、conv1d 13/13、bn1d 41/41、p1_lowering_extra 65/65、reduce_ncl1d 460/460、prod1d 171/171、in1d 45/45、gap1d 111/111、gmp1d 76/76、conv_batch 15/15、conv1d_batch 19/19、pool1d 148/148、pool1d_ext 139/139、softmax 25/25、resize 36/36、globalmaxpool 86/86、io_ncl1d 52/52、gemm_transa_dynamic 23/23、gemm_transa 63/63、doc_counts 15/15、ulp_report 23/23、e2e_registry 5/5、e2e_model 29/29、p4_evidence 8/8、guard 209/209、preflight 65/65、QA 26/26；fixtures 仅临时只读 symlink、跑后删除；`models/reports/p4_robustness.json` 已还原。
- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。验收口径与结论不变（Path C）。详见 `notes/xmnpu-p3-sdk-sync-20261228-r106.md`。
