# P1 Pool：rank-3 NCL（1D）MaxPool/AveragePool host lowering（Stage B：N≥1 batch，2026-12-26）

状态：**本地 144/144 PASS**（`tools/test_xmnpu_onnx_pool1d.py`，主机/离线，f16 计算 vs numpy fp32 显式循环参考）。
**仅主机/离线**，不触设备/adb/su/NPU；不改 guard/preflight/阈值/ELF/alias/内核库；不做 docs/SDK 同步；不 push。
rank-4 2D 池化基线见 `notes/xmnpu-pooling.md`（task-39/P1-ELEM，真机 5/5 PASS）；本提交**不改**该 2D 路径，rank-4 行为逐字节不变。
Stage A（N=1）见本文件历史小节；Stage B 在其上**仅移除 N==1 门禁**，N=1 行为逐字节不变。

## 范围（本提交落地）

- worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_pool1d_batch`，分支 `qwen/pool1d-batch`，基线 main `c747667`。
- **Stage B**：`MaxPool`/`AveragePool` rank-3 **NCL** `[N,C,L]`（1-D）host lowering，**N≥1（batch）**。约束：**f16 计算、静态 shape、常量参数路径**（无动态/量化池化）。
- 支持几何（与现有 2D 池化同口径）：`kernel_shape`（1-D，>=1，含 1 恒等）、`strides`（1-D，>=1）、`pads`（含非对称 `[begin,end]`）、`count_include_pad`（0/1，AveragePool）、`auto_pad`（importer 归一为 `NOTSET`+pads，含 SAME_UPPER/SAME_LOWER/VALID）。
- **复用而非复制**：rank-3 1D 池化在 lowering 内「升维」为等价 2D 池化几何 `[N,C,1,L]`（`KH=1, KW=K`；pad 映射 `[0,p_begin,0,p_end]`；stride `[1,s]`），直接走现有 2D pool 路径/kernel 选择（`maxpool_f16`/`avgpool_f16` 原语、scratch、boundary conversion）。未引入新 ELF/kernel/runtime，未复制池化算法。
- 图输入/输出注册与物理布局沿用 **Conv1d** 的 rank-3 NCL 契约（`notes/xmnpu-p1-conv-batch-n.md`）：逻辑 `NCL [N,C,L]`，物理 `NHWC [N,1,L,Cp]`（`Cp=ceil(C/16)*16`，f16 行 16B 对齐）。
- **不含 Stage C `pack_input`**：另一分支负责；`qwen/pool1d-batch` 基线无 Stage C，测试按 Stage A 方式手动 staging。

## 实现（`tools/xmnpu_lowering.py`，+12/-13）

Stage B 的核心洞察：**N>1 无需额外逐 batch 分解**——现有两条发射路径本就是 batch-aware 的（由 rank-4 N=2 pool 用例证明）：

1. **`xmnpu_kernels_pool` 展开路径**：kernel 展开按 batch 循环，`src_off`/`dst_off` 逐 batch 偏移，物理 NHWC `[N,1,L,Cp]` 每 batch 独立切片。
2. **gather+tile fallback**（多 band / 大窗口）：gather 维 `dims=[N, H*W, Cp]` 携带 batch 维，`copy2d` 逐 batch 偏置写出。

因此 Stage B 改动极小（见 `git diff`）：

1. **移除 `_pool_common_1d` 的 `N != 1` 门禁**（约 :4375）：删除 `if N != 1: raise E_LOWERING(...)`。其余 1D 几何校验、升维映射、复用 2D pool 发射全部不变。
2. **docstring 更新**（:4362）：Stage A scope（N=1）→ Stage B scope（N≥1），说明 N>1 无需分解、两条发射路径已 batch-aware。
3. **hint 更新**（:6279）：`rank-3 NCL N=1` → `rank-3 NCL N>=1`（不支持算子的诊断提示）。

> 消费者扫描注册（:463-474）、`_pool_common` 分流（:4306）、`_lower_pool` 输出注册（:4498/:4537）、`_io_entry` 的 `ncl1d` 分支均为 Stage A 既有代码，**本 Stage 未改**——它们本就按 `N` 参数化（`N*1*L*Cp*2` 物理 bytes、`logical_shape=(N,C,1,L)`），N>1 自然成立。

### fail-closed 门禁（显式 `E_LOWERING`/`E_SHAPE_INFER`，不崩溃/不静默截断/不静默误算）

`_pool_common_1d` 逐项校验，任一不满足即抛结构化错误（**N!=1 行已删除，其余不变**）：

| 条件 | 错误码 | 消息要点 |
|---|---|---|
| 输入 dtype 非 f16/f32（如 i8/u8/i32/i64/f64） | `E_LOWERING` | `input %r dtype %r unsupported`（f64 在图输入 dtype 门禁 :420 先拒） |
| 输入 rank != 3 | `E_LOWERING` | `requires rank-3 [N,C,L] input` |
| 输入非 lifted NCL buffer（rank!=4 / 非 ncl1d / H!=1 / W!=L / C,N,Cp 不一致） | `E_LOWERING` | `must be a lifted NCL pool buffer`（hint 指向 Conv1d 注册契约） |
| `kernel_shape` 长度!=1 或 <1 | `E_LOWERING` | `kernel_shape must be 1-D >= 1` |
| `strides` 长度!=1 或 <1 | `E_LOWERING` | `strides must be 1-D >= 1` |
| `pads` 长度不在 {0,2} / 负 pad | `E_LOWERING` | `pads must have 2 entries (1-D)` / `pads must be non-negative` |
| MaxPool `dilations` 长度!=1 或 !=1 | `E_LOWERING` | `dilations %r unsupported (requires dilation=1)` |
| `ceil_mode != 0` | `E_LOWERING` | `ceil_mode=1 unsupported` |
| `auto_pad != NOTSET`（importer 已归一，正常不触发） | `E_LOWERING` | auto_pad 未归一 |
| `storage_order != 0` | `E_LOWERING` | `storage_order unsupported` |
| `L + p_begin + p_end < KW`（空窗口） | `E_SHAPE_INFER` | empty pooling window |
| 推导 `OW != (L+p_begin+p_end-KW)//SW+1` | `E_SHAPE_INFER` | output length mismatch |

> rank-5 3D pool 在**图输入 rank 门禁**（:414 附近）即 `E_LOWERING("graph input 'x' has unsupported rank 5")`，不进入池化路径；非 f16/f32 图输入 dtype 在 :420 门禁先拒。故 rank-5/dilation>1/ceil_mode=1/非 f16 均 fail-closed，无半成品扩展。

## 语义与数值

- **MaxPool**：pad 位置填 `-inf`（ONNX 语义），窗口取 max；全 pad 窗口输出 `-inf`（f16 可表示）。
- **AveragePool**：pad 位置对和贡献 0；`count_include_pad=1` → 除数计入 pad 槽（恒为 K 槽）；`count_include_pad=0` → 除数为有效（非 pad）槽数；全 pad 窗口且 cip=0 为未定义（ONNX）→ lowering 拒绝（`E_LOWERING` zero-valid window）。
- **batch 独立性**：每个 batch `n` 的输出只依赖 batch `n` 的输入——物理 NHWC `[n,1,L,Cp]` 逐 batch 切片，展开/fallback 均按 batch 偏移，无跨 batch 串扰（测试用逐 batch 随机数据，任何 batch 混合/错位都会显著放大误差）。
- 计算精度：f16（现有 2D pool lowering / `xmnpu_kernels_pool` / graph_compiler interpret 语义）；对比基准为**独立显式循环 numpy fp32 参考**（测试内 `_ref_maxpool1d`/`_ref_avgpool1d`，不用 numpy 池化捷径）。
- 边界转换：图 f32 输入在 staging 时转 f16；输出 buffer 恒 f16（`_io_entry` dtype=f16），host 读回 f16→fp32 对拍。

## 限制（Stage B 明确不支持，fail-closed；与 Stage A 相同，仅 N>1 已解除）

- rank-5 3D pool：图输入 rank 门禁拒绝。
- `dilation > 1`：`E_LOWERING`（1D 池化要求 dilation=1）。
- `ceil_mode = 1`：`E_LOWERING`（与 2D 池化基线一致，仅支持 0/缺省）。
- 非 f16/f32 计算 dtype（i8/u8/i32/i64/f64 等）：图输入 dtype 门禁或池化 dtype 门禁拒绝。
- 动态 shape、量化池化：不支持（静态 shape、常量参数路径）。
- `storage_order != 0`：`E_LOWERING`。
- 空窗口 / AveragePool 全 pad 且 cip=0：`E_SHAPE_INFER`/`E_LOWERING`。
- rank-4 2D 池化行为**逐字节不变**（回归 `test_xmnpu_lowering.py` 311/311、`test_xmnpu_ir.py` 36/36 验证）。
- **Stage C `pack_input` 未实现**（另一分支负责）；测试用手动 staging。

## 测试与证据（主机/离线，2026-12-26）

`tools/test_xmnpu_onnx_pool1d.py`（自包含；`check(name,cond,detail)` 计数；`expect_err` 断言 `XmnpuError.code`；rng 种子 20261226；`tempfile.mkdtemp` 夹具跑后 `shutil.rmtree` 清理；不提交 symlink/tmp）。每正例：建 ONNX 图 → `import_onnx` → `lower_graph(precision="f16")` → `compile_graph`+`interpret` → 与显式循环 fp32 参考对拍；并断言 io 契约 `logical_layout=NCL / physical_layout=NHWC`。

复现命令（worktree 根）：

```bash
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_pool1d_batch"
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_pool1d.py
tools/mlvenv/bin/python tools/test_xmnpu_onnx_pool1d.py            # 144/144
# 回归（需 models/prepared/ + models/golden/mnist.npz：本地只读 symlink 主仓，跑后删除，不提交）
tools/mlvenv/bin/python tools/test_xmnpu_ir.py                     # 36/36
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py               # 311/311
tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv1d.py            # 13/13
tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv1d_batch.py      # 19/19
tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv_batch.py        # 15/15
tools/mlvenv/bin/python tools/test_xmnpu_p1_conv_diagnostics.py    # 6/6
```

### 覆盖矩阵（144 断言全 PASS = Stage A 92 − 1 个 N=2 负例 + 53 个 Stage B batch 断言）

**Stage A 矩阵（N=1，保留为回归）**：
- **MaxPool** × kernel{1,2,3} × stride{1,2} × pads{0, 非对称 (0,2)/(1,0)/(1,2)}；kernel=1 恒等。
- **AveragePool** × kernel{2,3} × stride{1,2} × pads{0,(1,0),(1,1),(0,2)} × `count_include_pad`{0,1}。
- **auto_pad**（经 importer 归一）：SAME_UPPER / SAME_LOWER / VALID（MaxPool 与 AveragePool）。
- **通道 padding**：`Cp==C`（C=16）与 `Cp>C`（C=5，Cp=16）。
- **f16 图输入 dtype**（ONNX FLOAT16 输入/输出）。
- **多 band 输出**：L=520, k2s2 → OL=260（>MAX_GATHER_K=64 触发 gather banding）。
- **链式**：Conv1d→MaxPool、MaxPool→MaxPool（ncl1d 中间 buffer）。

**Stage B batch 矩阵（新增）**：
- **batch MaxPool**：N=2 k2s1p0、N=2 k2s2p0、N=3 k3s2p0（C=5→Cp16）、N=4 k2s1p02（非对称右 pad）、N=2 k2s2p12（边缘 clamp）——shape+numeric。
- **batch AveragePool**：N=2 k2s2p10 cip0（fallback）、N=3 k3s1p0 cip1（kc-asm 全窗口）、N=2 k2s2p11 cip1（fallback）——shape+numeric。
- **batch auto_pad**：N=2 SAME_UPPER（L=7,K=3,S=2,OL=4）——numeric。
- **batch f16 图输入 dtype**：N=2 FLOAT16 输入/输出——numeric。
- **batch 多 band**：N=2 L=520 k2s2 → OL=260（banded fallback）——shape(断言 OL==260)+numeric。
- **链式 batch**：Conv1d→MaxPool N=2 / N=3（ncl1d 中间 buffer，tol 3e-2）、MaxPool→MaxPool N=2（ncl1d 中间 buffer）——shape+numeric。
- **负例（结构化错误，不崩溃）**：rank-5、dilation=2、ceil_mode=1、f64 dtype、i8 dtype、错误声明输出 shape（`E_SHAPE_INFER`）、空窗口 L=2 k3（`E_SHAPE_INFER`）、AveragePool cip=0 全 pad 窗口（`E_LOWERING`）。**N=2 负例已删除**（N=2 现受支持）。

### 数值最大误差（f16 计算 vs fp32 显式循环参考，绝对误差；Stage B batch 用例，种子 20261226）

| 用例 | max_abs_err |
|---|---|
| max_n2_k2_s1_p0 | 0.000475 |
| max_n2_k2_s2_p0 | 0.000450 |
| max_n3_k3_s2_p0（C=5→Cp16） | 0.000674 |
| max_n4_k2_s1_p02 | 0.000658 |
| max_n2_k2_s2_p12 | 0.000502 |
| max_n2_multiband（OL=260，banded fallback） | **0.000977**（总体最大） |
| max_n2_f16_in | 0.000444 |
| avg_n2_k2_s2_p10_cip0（fallback） | 0.000311 |
| avg_n3_k3_s1_p0_cip1（kc-asm） | 0.000721 |
| avg_n2_k2_s2_p11_cip1（fallback） | 0.000661 |
| max_n1_k2_s2_p0（N=1 回归） | 0.000106 |
| avg_n1_k2_s2_p11_cip1（N=1 回归） | 0.000207 |

**Stage B 总体最大绝对误差 = 0.000977**（多 band OL=260 N=2 用例），远低于测试容差 `atol=rtol=2e-2`（链式 Conv1d→MaxPool 用 3e-2）。误差来源为 f16 累加/边界转换（池化不放大误差），符合 f16 ≤1–2 ULP 目标量级。N=1 回归用例误差与 Stage A 同量级（行为逐字节不变）。链式 Conv1d→MaxPool（N=2/3）与 MaxPool→MaxPool（N=2）数值 PASS（ncl1d 中间 buffer 逐 batch 衔接正确）。

## 回归结论

- `test_xmnpu_ir.py` 36/36、`test_xmnpu_lowering.py` 311/311、`test_xmnpu_onnx_conv1d.py` 13/13、`test_xmnpu_onnx_conv1d_batch.py` 19/19、`test_xmnpu_onnx_conv_batch.py` 15/15、`test_xmnpu_p1_conv_diagnostics.py` 6/6 —— 全 PASS，rank-4 pool / conv 路径未改坏。
- `py_compile` OK（`xmnpu_lowering.py`、`test_xmnpu_onnx_pool1d.py`）。
- 无架构阻塞：rank-3 pool 的 graph IO / physical layout 复用 Conv1d 的 NCL/NHWC 契约，两条发射路径本就 batch-aware，**无需重构**；Stage B 仅移除 N==1 门禁（+12/-13 行）。`pack_input` 的 rank-3 NCL 分支为既有 Stage C 缺口（另一分支负责，测试内手动 staging 绕过，与本提交无关）。
- `test_xmnpu_onnx_gap1d.py`：基线 `c747667` 不含 Gap1d，跳过。

## 遗留 / 后续（非本 Stage）

- **Stage C `pack_input`**：rank-3 NCL batch 输入的 pack（另一分支负责）；本分支测试用手动 staging。
- rank-5 3D pool；`dilation>1`；`ceil_mode=1`；非 f16 计算。均保持 fail-closed，待后续 Stage 按 Conv batch 扩展口径推进。
- 真机验证：本 Stage 仅主机/离线；真机最小用例待集成轮（持锁、超时、最小规模）后再做。
- docs/SDK 同步：集成轮统一处理（本提交不触）。

## 历史：Stage A（N=1，基线 `b5fc081`，92/92）

Stage A 落地 rank-3 NCL 1D MaxPool/AveragePool 的 N=1 host lowering（升维为等价 2D 池化、复用 2D pool 路径/kernel 选择、Conv1d Stage A 的 NCL/NHWC 注册契约），92/92 本地 PASS，最大误差 0.000935（多 band OL=260）。N>1 当时显式 `E_LOWERING` fail-closed。Stage B 在其上仅移除该门禁，N=1 行为逐字节不变。

_最后更新：2026-12-26（P1 rank-3 NCL 1D MaxPool/AveragePool **Stage B：N≥1 batch** 落地，144/144 本地 PASS，最大误差 0.000977；N=1 与 rank-4 行为逐字节不变）。_