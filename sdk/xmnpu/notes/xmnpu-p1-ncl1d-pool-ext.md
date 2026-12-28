# P1 Pool1d 扩展（task Q5）：rank-3 NCL MaxPool/AveragePool 的 dilation>1 与 ceil_mode=1（2026-12-28）

状态：**本地 139/139 PASS**（`tools/test_xmnpu_onnx_pool1d_ext.py`，主机/离线，f16 计算 vs ONNX `ReferenceEvaluator` fp32 + 独立显式循环 numpy 参考）。最大误差 **0.000890**（全用例）。
**仅主机/离线**，不触设备/adb/su/NPU；不改 guard/preflight/阈值/ELF/alias/内核库/SDK；不 push。
基线：worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_pool1d_ext`，分支 `qwen/pool1d-ext`，基线 main `6c571b5`。
rank-3 NCL 1D 池化 Stage A/B 基线见 `notes/xmnpu-p1-pool1d.md`（144/144，N≥1）；rank-4 2D 池化基线见 `notes/xmnpu-pooling.md`。**本扩展不改 rank-4 2D 路径**（其 dilation/ceil 仍 fail-closed，逐字节回归）。

## 范围（本提交落地）

在现有 rank-3 NCL `[N,C,L]` 1D 池化 lowering 基础上，**保守扩展**以下组合（仅经 gather+tile fallback 路径）：

- **MaxPool `dilations>1`**：核抽头摊开到 padded 位置 `o*S + k*dil`。
- **MaxPool `ceil_mode=1`**：输出长度向上取整；越界抽头读 `-inf` pad。
- **AveragePool `ceil_mode=1`**：越界抽头读 `0` pad；除数按 `count_include_pad`。
- **MaxPool `dilation>1` 且 `ceil_mode=1`** 组合。

`AveragePool` **无 `dilations` 属性**（ONNX 规范），checker 直接拒绝 `AveragePool+dilations`，故 AveragePool dilation 不适用（非本项目限制，是 ONNX 语义）。

## ONNX 语义（调查结论，对照 ReferenceEvaluator/独立 numpy）

- **dilation（仅 MaxPool）**：有效核 `eff_k=(K-1)*dil+1`；窗口 o 的抽头在输入位置 `o*S - pl + k*dil`（k=0..K-1）；越界（`<0` 或 `>=L`）位置按 `-inf`（MaxPool pad 语义）。AveragePool 无 dilation。
- **ceil_mode=1 输出长度**：`num = L + pl + pr - eff_k`；`OL = ceil(num/S) + 1`，并遵循 importer/ONNX 边界规则 `if (OL-1)*S >= L+pl: OL -= 1`（裁剪掉完全越界的末窗）。`num < 0` → 输出长度 <1 → fail-closed（`E_SHAPE_INFER`）。
- **越界窗口/零有效窗口**：MaxPool 全 `-inf` 窗口输出 `-inf`（f16 可表示）；AveragePool `count_include_pad=0` 且窗口零有效槽为未定义 → lowering 拒绝（`E_LOWERING` zero-valid window，既有行为）。
- **count_include_pad / 分窗平均**：`cip=1` → 除数恒为 K（pad 槽计入）；`cip=0` → 除数为有效（非 pad、非越界）槽数。ceil 越界槽对 cip=0 不计入除数、对 cip=1 计入。
- **关键发现**：importer 的 ceil 形状规则（`tools/xmnpu_onnx_importer.py` pool 形状推断）与 ONNX/ReferenceEvaluator 在本任务覆盖的全部用例上一致（含 `o-=1` 边界裁剪）；对拍验证见测试 `OR==numpy` 项（ReferenceEvaluator vs 独立 numpy，容差 1e-5，全过）。

## 支持矩阵

| 算子 | dilation | ceil_mode | 路径 | 状态 |
|---|---|---|---|---|
| MaxPool | =1 | =0 | kc-asm `xmnpu_kernels_pool`（优先）/ fallback | 既有，逐字节不变 |
| MaxPool | >1 | 任意 | gather+tile fallback | **本扩展新增** |
| MaxPool | =1 | =1 | gather+tile fallback | **本扩展新增** |
| AveragePool | （无属性） | =0 | kc-asm / fallback | 既有，逐字节不变 |
| AveragePool | （无属性） | =1 | gather+tile fallback | **本扩展新增** |
| rank-4 2D MaxPool/AveragePool | 任意 | 任意 | — | **仍 fail-closed**（`_pool_common` 未改，逐字节回归） |
| AveragePool + dilations | — | — | — | ONNX checker 拒绝（语义不适用） |

## 实现（`tools/xmnpu_lowering.py`）

改动集中在 rank-3 路径，rank-4 路径零改动：

1. **`_pool_common_1d`**：移除原 `dilations!=1` / `ceil_mode!=0` 拒绝门禁；改为读取 `dilations[0]`（默认 1）与 `ceil_mode`（默认 0），并按 ONNX 规则推断 `OW`（含 `eff_k`、ceil 的 `o-=1` 边界裁剪、`num<0`/`OW<1` → `E_SHAPE_INFER`）。返回元组仍为 15 元 + rank 3。
2. **`_lower_pool`**：
   - rank-3 时读取 `dil`/`ceil_mode`（rank-4 恒 `dil=1`/`ceil=0`，保证 2D 路径发射逐字节不变）。
   - **kc-asm 门控**：`xmnpu_kernels_pool` 仅在 `dil==1 and ceil_mode==0` 时尝试发射；否则走 gather+tile fallback（POOL 原语不支持 dilation/ceil，明确回退而非静默误算）。
   - AveragePool 的 `avg_scale_pos`（cip=0 分窗除数）改为 **dilation/ceil 感知**：列索引 `cols = o*SW - pl + kw*dil`，有效计数 `((cols>=0)&(cols<W)).sum`；零有效窗口仍拒绝。
3. **`_pool_fallback`**：新增 `dil=1` 参数；
   - **tail padding**：`max_tap_w = (OW-1)*SW + (KW-1)*dil`，`tail = max(0, max_tap_w - (W+pl+pr-1))`。ceil/dilation 把末窗抽头推出 padded buffer 时，加宽 pad buffer `tail` 列（MaxPool 填 `-inf`、AveragePool 填 0），越界抽头读 pad 值（max 忽略、avg 加 0）。
   - 抽头索引 `kw` → `kw*dil`。
   - **dil=1 / ceil=0（rank-4 与既有 rank-3 路径）→ tail=0、索引不变 → 发射逐字节不变**。

> 未引入新 ELF/kernel/runtime/原语；未复制池化算法；dilation/ceil 全部复用既有 gather+tile fallback（`_POOL_GATHER_K_MAX=64` 分 band、`copy2d` 逐 batch 写出）。

## 限制（fail-closed，明确诊断，不崩溃/不静默截断/不静默误算）

| 条件 | 错误码 | 说明 |
|---|---|---|
| rank-4 2D pool `dilations!=1` | `E_LOWERING`/`E_SHAPE_INFER` | `_pool_common` 未改，2D dilation 仍拒绝（逐字节回归） |
| rank-4 2D pool `ceil_mode!=0` | `E_LOWERING`/`E_SHAPE_INFER` | 同上，2D ceil 仍拒绝 |
| `AveragePool` 带 `dilations` | ONNX `ValidationError` | 语义不适用（checker 拒绝） |
| MaxPool `eff_k > L+pl+pr`（输出长度<1） | `E_SHAPE_INFER` | 空/越界窗口 |
| AveragePool cip=0 零有效窗口 | `E_LOWERING` | 既有 zero-valid window 拒绝 |
| 输入 dtype 非 f16/f32、rank!=3、非 lifted NCL buffer | `E_LOWERING` | 既有门禁不变 |

**未做/阻塞**：无。dilation>1 与 ceil_mode=1（MaxPool）、ceil_mode=1（AveragePool）均已在 gather+tile fallback 上正确实现并对拍通过；未发现架构不可行组合。kc-asm 原语路径不支持 dilation/ceil（属既有原语能力边界，非本任务范围），故这些组合明确回退到 fallback。

## 测试与复现（仅主机）

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_pool1d_ext"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_pool1d_ext"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_pool1d_ext.py   # 139/139，max_err=0.000890
tools/mlvenv/bin/python tools/test_xmnpu_onnx_pool1d.py       # 148/148（旧负例 dilation=2/ceil_mode=1 改为正例）
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py          # 311/311（需 models/prepared/mnist.onnx，离线缺失时 mnist 段阻塞）
tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv1d.py       # 13/13
tools/mlvenv/bin/python tools/test_xmnpu_onnx_gap1d.py        # 111/111
tools/mlvenv/bin/python tools/test_xmnpu_onnx_gmp1d.py        # 76/76
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_pool1d_ext.py
```

- **新测试** `tools/test_xmnpu_onnx_pool1d_ext.py`（139 项）：
  - 正例：MaxPool dilation>1（N=1/2、L 奇偶/小尺寸、k∈{2,3}、stride∈{1,2,3}、pad、dil∈{2,3,4}）；MaxPool ceil_mode=1（k/stride/pad/N/L 奇偶）；MaxPool dilation+ceil 组合；AveragePool ceil_mode=1（cip 0/1、pad、N=2、L 奇偶）；链式 Conv→MaxPool(dilation)、Conv→AveragePool(ceil)、Conv→MaxPool(ceil) N=2。
  - 对拍：每例 vs ONNX `ReferenceEvaluator`（fp32）+ 独立显式循环 numpy（`_ref_maxpool1d`/`_ref_avgpool1d`/`_ref_conv1d`，无 numpy 池化捷径）；并交叉验证 ReferenceEvaluator≈numpy（容差 1e-5）。容差 `atol=rtol=2e-2`（f16，池化不放大误差）。**最大误差 0.000890**。
  - 负例：rank-4 dilation=2 / ceil_mode=1 仍拒绝；AveragePool+dilations checker 拒绝；MaxPool `eff_k>L` 拒绝。
  - 自包含临时 fixture（`tempfile.mkdtemp`），`finally` 清理。
- **旧测试更新** `tools/test_xmnpu_onnx_pool1d.py`：原负例 `neg dilation=2`、`neg ceil_mode=1`（期望 `E_LOWERING`）因新支持改为正例 `pos dilation=2 numeric`、`pos ceil_mode=1 numeric`（对拍 dilation/ceil 感知参考）；`_ref_maxpool1d` 扩展 `dil`/`ceil` 参数（dil=1/ceil=0 行为不变）。计数 144→148（两负例各拆为 io×2 + numeric×1）。
- **回归**：pool1d 148/148、lowering 311/311、conv1d 13/13、gap1d 111/111、gmp1d 76/76、py_compile OK。
- **环境注记**：`test_xmnpu_lowering.py` 的 mnist golden 段需 `models/prepared/mnist.onnx` + `models/golden/mnist.npz`（工作树未跟踪、需下载）；离线环境缺失时该段阻塞（`E_MODEL_PARSE model file not found`），与 pool 改动无关——pool 段（maxpool/avgpool/gap_accuracy、pool_stats）在崩溃前已 PASS，且 pool_fallback_k64 段经定向验证未受改动影响（rank-4 dil=1/ceil=0 → tail=0、索引不变）。完整 311/311 需在具备 mnist 模型的环境运行。

## 结论

task Q5 架构**可行**：rank-3 NCL 1D 池化的 dilation>1（MaxPool）与 ceil_mode=1（MaxPool/AveragePool）经既有 gather+tile fallback 正确实现，对拍 ONNX ReferenceEvaluator/独立 numpy 通过（最大误差 8.9e-4，远小于 f16 容差 2e-2）；rank-4 2D 路径与既有 dil=1/ceil=0 行为逐字节回归；不可组合（AveragePool dilation、rank-4 dilation/ceil）保持明确 fail-closed 诊断。无 fake PASS、无大面积重构、无新原语。
## 集成记录（Round 98，`flash/integrate-r98`）

- 2026-12-28 由 lead 派发（Round 98）；worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r98`（分支 `flash/integrate-r98`，基线 main `69212df` = Round 97 校准提交；TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r98`）。
- 仅 cherry-pick 源分支 `qwen/pool1d-ext@75814b7`（父 `6c571b5`）→ `b136f42`；4 files +693/-32（`tools/xmnpu_lowering.py` +65/-19、`tools/test_xmnpu_onnx_pool1d.py` +36/-13、`tools/test_xmnpu_onnx_pool1d_ext.py` 499 行新建、本笔记 93 行新建）；无冲突；未带源分支基线历史；保留 main 的 R94–R97、ULP Path C、AB2b 备注。
- 复审：rank-4 2D pool 路径（`_pool_common` 未改、`_lower_pool` rank-4 恒 dil=1/ceil=0）与既有 rank-3 标准路径 12 例 plan md5 与 `69212df` 逐项一致（逐字节不变）；kc-asm `xmnpu_kernels_pool` 仅 `dil==1 and ceil_mode==0` 使用，否则回退 gather+tile fallback（`probe_fallback.py` 确认 dil=2/ceil=1/组合均无 pool 节点）；AveragePool 无 `dilations` 属性（ONNX checker 拒绝，语义不适用）。
- 实测（本 worktree，日志在 TMPDIR）：pool1d_ext **139/139**（max 0.000890）、pool1d **148/148**、lowering 311/311、conv1d 13、gap1d 111、gmp1d 76、globalmaxpool 86、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、concat1d 32、pad1d 65、io_ncl1d 52、softmax 25、resize 36、ncl1d_act 23、bn1d 41、ops_kernels 8/8、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、p4_evidence 8/8、ulp_report 23/23（首跑因 worktree `artifacts` 为 symlink 致 `npz_ambiguous_key`，置根临时单数组 npz 后 PASS，已删，非回归）、e2e_registry 5/5、e2e_model 29/29、pool_local 13、slice1d 38、split1d 33、layout_ops 30/30、bcast 16、robustness 40/40、compile 32/32、ncl1d_bcast 35、ncl1d_bcast_pos 40、py_compile OK、QA 26/26（35.2s，FAILS []）。fixtures 仅临时只读 symlink、跑后删除。
- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven；无新 ELF/kernel/ABI/guard/阈值/默认行为/验收口径变更。同步记录：`notes/xmnpu-p3-sdk-sync-20261228-r98.md`、`notes/xmnpu-toolchain-status.md` §152。
