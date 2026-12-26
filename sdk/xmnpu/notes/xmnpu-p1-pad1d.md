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
| `mode="edge"` | `E_LOWERING` |
| `constant_value != 0` | `E_LOWERING` |
| 负 pads | `E_ATTR_VALUE`（importer 拦截） |
| rank-5 | `E_LOWERING` |
| f64 / 动态 shape | fail-closed（dtype/shape 校验） |
| reflect 且 N/C 轴 pad ≠ 0 | `E_LOWERING` |
| reflect 且 `pl0/pl1 >= L` | `E_LOWERING` |

rank-2 NC / rank-3 NLC / rank-4 NCHW Pad 既有行为**未改变**（pads 顺序、校验、copy2d 路径均保留）。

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

_最后更新：2026-12-26（P1 rank-3 NCL Pad 主机 lowering，65/65 测试通过，回归全绿）。_