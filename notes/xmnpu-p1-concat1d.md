# P1 rank-3 NCL [N,C,L] f16 Concat 主机 lowering

> 分支 `qwen/concat1d`（基线 main `67acc35` = Round90）。仅主机 / 离线 / interpret 对拍；
> 未触设备、无新 ELF/kernel/runtime/plan ABI、不改 guard/preflight/阈值/importer/IR。
> Round91 并行集成 `qwen/pad1d`（Pad 不在本任务范围，本基线尚无 pad1d）。

## 1. 语义与实现

ONNX `Concat` 在 rank-3 NCL `[N,C,L]` f16 张量上的主机 lowering。输入可来自
Conv1d / Pool1d / BN1d / Activation / 图输入等 ncl1d（lifted）生产者，或纯 NLC 图输入。

### 检测与分派（`tools/xmnpu_lowering.py` `_lower_concat`，rank==3 分支）

- 对每个输入 `_ensure_ready(src)` 取 ready 元数据；`ncl_flags = [bool(sr.get("ncl1d"))]`。
- **全 ncl1d** → 走新 `_lower_concat_ncl1d`（NCL 路径）。
- **混合 ncl1d 与 NLC** → fail-closed `E_LOWERING`（"mixing NCL (ncl1d) and NLC rank-3
  inputs is unsupported"），不静默错布局。
- **全 NLC**（无 ncl1d）→ 走既有 rank-3 NLC 路径，**字节不变**（回归保护）。

### `_lower_concat_ncl1d`（新增方法）

输出 rank-3 NCL `[N',C',L']`，物理 NHWC `[N,1,L',Cp']`，`Cp'=_align16(C')`。
逐输入校验：rank==4 需 `H==1`（lifted 2-D）；rank==3 需 `H==W==L==1`（GAP `[N,C,1]`）；
`ncl_logical_shape` 须与 graph shape 一致；否则 `E_LOWERING`/`E_SHAPE_INFER`。

按归一化 axis（0=N、1=C、2=L；负 axis 已归一化）分派，全部用 `copy2d` 物理拷贝：

- **axis 0（N）**：要求 `(C_i,L_i)==(C',L')` 且 `Cp_i==Cp'`；
  `copy2d(rows=N_i*L_i, copy=Cp', src_row=dst_row=Cp', dst_off=off*L'*Cp')` 逐 batch 拷贝。
- **axis 1（C）**：要求 `(N_i,L_i)==(N',L')`；`Cp_i` 须 `==_align16(C_i)`（否则
  `E_LOWERING` "channel layout mismatch"）；
  `copy2d(rows=N'*L_i, copy=C_i, src_row=Cp_i, dst_row=Cp', dst_off=off)`。
  **仅拷逻辑通道 `C_i`（不覆盖 16 对齐 pad）**，逐行按 `Cp'` 行距写入，因此各输入
  `C_i` 非 16 对齐、输出 `C'` 跨 `Cp'` 边界（如 10+10=20 跨 Cp=16）均正确对齐。
- **axis 2（L）**：要求 `(N_i,C_i)==(N',C')` 且 `Cp_i==Cp'`；
  逐 n `copy2d(rows=L_i, copy=Cp', src_off=n*L_i*Cp', dst_off=(n*L'+off)*Cp')` 逐行拷贝。

末尾校验各轴 sum 与输出维一致，否则 `E_SHAPE_INFER`。
输出 ready 元数据：`{buf, rank:4, N:N', H:1, W:L', C:C', Cp:Cp', logical_shape:(N',C',1,L'),
ncl1d:True, ncl_logical_shape:(N',C',L')}` —— 与 Stage C IO / `_io_entry` NCL 契约兼容
（`logical_layout="NCL"`、`physical_shape=[N,1,L,Cp]`、`channel_pad/channel_logical`）。

### `_finish` 输出 buffer 定尺修复（rank-3 分支）

原代码对 rank-3 一律按 `shape[0]*shape[1]*Cp`（NLC 语义，`shape[1]=L`）定尺。NCL 输出
`shape[1]=C`，会欠定尺。改为：

```python
elif len(shape) == 3:
    if r.get("ncl1d"):
        nb *= shape[0] * shape[2] * r["Cp"]   # NCL [N,C,L] 物理 [N,1,L,Cp] = N*1*L*Cp
    else:
        nb *= shape[0] * shape[1] * r["Cp"]   # NLC [N,L,C] = N*L*Cp（不变）
```

**必要性**：axis-1 C concat 且 `C'` 非对齐、`L'` 较大时，`copy2d` 的 `need_dst` 按
`(N'*L'-1)*Cp' + C'` 计，而旧 `out_bytes` 仅 `N'*C'*Cp'*2`，当 `N'*L'*Cp'*2 > 4096`
且 `C' < L'` 时输出 buffer 不足 → unpack reshape 失败。NLC 行为不变；GAP rank-3 输出
非 copy2d，循环不匹配，不受影响。

## 2. 支持范围

- 输入：多个 rank-3 NCL f16 静态 `[N,C_i,L]`（ncl1d lifted 生产者或图输入），或全 NLC。
- axis：0/1/2，负 axis（-1/-2/-3）归一化；默认 axis=0。
- 输入数量 ≥1（单输入为拷贝语义，输出=输入内容、新 buffer）。
- 上游：Conv1d / MaxPool1d / AveragePool1d / GlobalAveragePool1d / BN1d / Activation。
- 下游：Conv1d / Relu / MaxPool1d / BN1d / AveragePool1d。
- C 轴对齐：各输入 `C_i` 非 16 对齐、输出 `C'` 跨 `Cp'` 边界均正确（逐行 contiguous 拷贝）。

## 3. fail-closed（结构化 E_* 诊断，不静默截断/错布局）

| 场景 | 错误码 | 说明 |
|---|---|---|
| NCL/NLC 混用 | `E_LOWERING` | mixing NCL (ncl1d) and NLC rank-3 inputs |
| 非 concat 轴维不匹配（如 axis1 但 N 不同） | `E_SHAPE_INFER` | importer/lowering 拒绝 |
| axis 越界（rank-3 axis=3 / -4） | `E_ATTR_VALUE` | axis out of range for rank 3 |
| rank-5 输入 | `E_LOWERING` | unsupported rank 5 |
| 零尺寸 | `E_SHAPE_INFER` | 既有 concat 零输入拒绝 |
| ncl1d logical shape 与 graph shape 不符 | `E_LOWERING` | ncl1d logical NCL ... does not match |
|  lifted buffer 非 H==1 / GAP 非 [N,C,1] | `E_LOWERING` | not a lifted NCL buffer |
| C 轴 channel layout 不符 | `E_LOWERING` | channel layout mismatch |

## 4. 限制

- 仅主机 / interpret 对拍；**未真机验证**（待集成轮）。
- 不支持混合 NCL/NLC、动态 shape、f64/f32 直接进 Concat（图输入 f32 经 Stage C
  pack_input 转 f16；rank/dtype 不支持者在 importer/lowering 清晰拒绝）。
- 无新 ELF/kernel/runtime/plan ABI；纯主机 copy2d 拷贝，无新内核。
- Pad 不在本范围（Round91 并行集成 `qwen/pad1d`）。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_concat1d"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_concat1d"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_concat1d.py     # 新增 32 项
```

## 6. 实测误差与测试计数

新增 `tools/test_xmnpu_onnx_concat1d.py`（自包含 numpy fp32 参考 + GC interpret 对拍）：

- **PASS=32 FAIL=0**。
- 纯 Concat（f16 可精确表示的整数输入，逐元素拷贝）：**最大误差 = 0**（ATOL_EXACT=1e-6）。
- 链式算子（Conv/Pool/BN 含 f16 算术）：**最大误差 = 0.00096488**（ATOL_CHAIN=2e-2）。
- 覆盖：axis 0/1/2、负 axis -1/-2/-3、N=1/2、C 对齐/非对齐/跨 16（10+10=20、12+12=24、
  16+16=32）、L 奇偶、2/3 输入、不同 C_i、单输入拷贝、大 L 非对齐 C（验证 `_finish` 定尺）；
  链式 conv→cat→conv/relu/maxpool、bn→cat→bn、pool→cat(axis2)→avgpool、gap→cat(axis1)、
  relu→cat→relu；fail-closed 异常码断言；rank-3 NLC Concat 既有行为回归（axis0/axis2）。

回归（全部通过，无退化）：

| 套件 | 计数 |
|---|---|
| lowering | 311/311 |
| bcast (ncl1d_bcast) | 38 |
| act (ncl1d_act) | 23 |
| bn1d | 41 |
| io_ncl1d | 52 |
| gmp1d | 76/76 |
| globalmaxpool | 86/86 |
| pool1d | 144/144 |
| gap1d | 111/111 |
| IR | 36/36 |
| conv1d | 13 |
| conv1d_batch | 19 |
| ct1d (convtranspose1d) | 30 |
| ct1d_batch (convtranspose1d_batch) | 35 |
| py_compile (tools/xmnpu_*.py) | OK |

## 7. 改动文件

- `tools/xmnpu_lowering.py`：`_lower_concat` rank-3 NCL 检测分派 + 新增
  `_lower_concat_ncl1d` + `_finish` rank-3 输出 buffer 定尺修复（+123 行）。
- `tools/test_xmnpu_onnx_concat1d.py`：新增测试（32 项）。
- `notes/xmnpu-p1-concat1d.md`：本文档。

仅主机、未设备、no guard/ELF/kernel 改动。
---

## 8. Round 93 集成记录（flash/integrate-r93，2026-12-26）

- 基线/分支：`1dbf705`（Round92 校准提交）/ `flash/integrate-r93`（worktree `.../flash_integration_r93`；TMPDIR `.tmp_flash_r93`）；**仅 cherry-pick `qwen/concat1d@fdf545e` 单提交**（父 `67acc35`，3 files +894/-1：`tools/xmnpu_lowering.py` +129/-1、`tools/test_xmnpu_onnx_concat1d.py` 32 项新建、`notes/xmnpu-p1-concat1d.md` 138 行新建），**未 pick 其基线 `67acc35`**（R90 已在 main）；自动合并 `_finish` hunk：上游 `_finish` rank-3 NCL 定尺 `nb *= shape[0] * shape[2] * r["Cp"]` 与 R91 Pad1d 已有 `nb *= N*W*Cp` **语义等价**，最终表达式 `nb *= shape[0] * shape[2] * r["Cp"]`（`shape[0]=N`、`shape[2]=W`），保留 R91 行为；提交 `8d68359`，diff vs `1dbf705` 为 **3 files +889/-0**（lowering +124、test 627、note 138；上游 -1 hunk 已被 R91 等价实现吸收，无净删除）。
- 保留：R91 Pad1d（`_finish` rank-3 NCL sizing、NCL pads 顺序、reflect 仅 L 轴）、R92 证据/验收计数口径（真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标），R89/R90 ncl1d 链（激活/Add-Sub-Mul、通道偏置、`_ncl1d_const_bias_buf`、`_f32_activation_layout` 14 元组、`_init_state` ncl_lift 消费者七者），IR registry **87 不变**、`LOWERING_OPS` **49 不变**；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。
- 语义：ONNX **rank-3 NCL `[N,C,L]` f16 `Concat` 主机 lowering**（axis 0=N / 1=C / 2=L；负 axis -1/-2/-3），全输入 ncl1d 时进入 `_lower_concat_ncl1d`（axis-wise copy2d：axis0 按 N 段、axis1 按 C 段（仅拷贝逻辑 C 通道，输出 `Cp_out=align16(Co)` 重对齐）、axis2 按 L 段；输出保持 ncl1d lifted-ready 元数据 `logical_shape`/`ncl_logical_shape`，供下游 Conv1d/Pool1d/BN1d/Activation 与 Stage C pack/unpack）；**全 NLC 输入保持既有 Concat 路径字节不变**；**NCL/NLC 混用 fail-closed `E_LOWERING`**（不静默重解释）。`_finish` rank-3 NCL 输出 buffer 定尺修复为 `N*L*Cp`（修复 C 轴非对齐时的欠定尺，如 C=10+10=20、12+12=24、200）。纯 Concat bit-exact（max error **0**），链式最大误差 **0.00096488**（ATOL_CHAIN=2e-2）；rank-5 `E_LOWERING`、axis 越界 `E_ATTR_VALUE`、维度不匹配 `E_SHAPE_INFER`、零尺寸拒绝。
- 限制（fail-closed，结构化 `E_*`）：仅主机 / `interpret` 对拍，**未真机验证**；不支持混用 NCL/NLC、动态 shape、f64/f32 直接进 Concat（图输入 f32 经 Stage C pack_input 转 f16）、rank-5；无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/阈值/默认行为/融合框架/QA；`Pad` 为 Round91 单独范围（本文档 §4 仍保留上游分支的“Pad 不在本范围”历史表述，以本节为准）。
- 测试：新增 `tools/test_xmnpu_onnx_concat1d.py` **32/32 PASS**（自包含 numpy fp32 参考 + `GC.interpret`；纯 Concat 最大误差 0；链式 0.00096488；axis 0/1/2、负 axis、N=1/2、C 对齐/非对齐/跨 16、L 奇偶、2/3 输入、不同 C_i、单输入拷贝、大 L 非对齐 C；链式 conv→cat→conv/relu/maxpool、bn→cat→bn、pool→cat(axis2)→avgpool、gap→cat(axis1)、relu→cat→relu；fail-closed 异常码断言；rank-3 NLC 回归）。
- 主机回归：`.tmp_flash_r93/`（fixtures 仅临时只读 symlink，跑后删除；全部 RC=0）：**42 条目 + QA 26/26 全绿**，计数（concat1d 32、lowering 311、IR 36、ncl1d_bcast 38、ncl1d_act 23、bn1d 41、io_ncl1d 52、gmp1d 76、globalmaxpool 86、pool1d 144、gap1d 111、conv1d 13、conv1d_batch 19、convtranspose1d 30、ct1d_batch 35、conv_batch 15、conv_diag 6、pad1d 65、e2e_registry 5、e2e_model 29、passes 35、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、ULP 2 PASS、io_cache 17、memplan 40、tilegen 190、convgen 43、combo 1、model_lib 8、onnx_int8 3、int8_graph_compile 16、int8_quant_dd PASS、int8_qdq 6、int8_qadd 6、compile 32、onnx_conv --local-only 9、gather_k64 13、fsr402_scale PASS、QA 26/26（45.3s））；py_compile 通过。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r93.md`。
- **仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**。
