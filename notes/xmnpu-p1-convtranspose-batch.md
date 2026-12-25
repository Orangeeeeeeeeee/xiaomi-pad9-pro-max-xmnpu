# P1 ConvTranspose batch N>1 主机 lowering（rank-4 NCHW）

> 日期：2026-12-26 主机落地 · 分支 `qwen/convtranspose-batch`（基线 main `0f8923d`）
> 状态：**主机本地 PASS**；仅离线/主机验证，未触设备/adb/su/NPU，未上真机。

## 1. 改动

- `tools/xmnpu_lowering.py`（`_lower_conv`）：
  - 移除 `is_ct 且 N != 1` 的显式 `E_LOWERING`（原 4853–4856）。rank-4 ConvTranspose
    现在与 Conv/Conv1d 一样落入 N>1 逐 batch 路径。
  - 输入门禁 `xr["rank"] != 4 or (xr["N"] != 1 and is_ct)` → `xr["rank"] != 4`
    （CT 不再单独要求 N=1）；CT 报错文案改为 "must be rank-4 NCHW"。
  - **CT stride 零插入/上采样改为逐 batch**：垂直/水平零插入循环外层加 `for n in range(N)`，
    `_copy2d` 的 `src_off`/`dst_off` 按 batch 偏移（`n*H0*W0*Cp0` / `n*Hs*W0*Cp0` 等，元素单位）。
    N=1 时偏移为 0，与改动前的单图路径逐字节一致。
  - 逐 batch Conv 循环（原 4994–5015）注释更新为 "Conv and ConvTranspose"。
  - `_CONVTRANSPOSE_HINT` 与 `STRUCTURAL["ConvTranspose"]` 文案：N=1 → N>=1（N>1 逐 batch）。
- **rank-3 ConvTranspose1d N>1 保持 fail-closed**（4837–4844，`E_LOWERING`
  "rank-3 NCL output unsupported"），绝不静默放行未验证路径。
- 测试：新增 `tools/test_xmnpu_onnx_convtranspose_batch.py`（自包含，24 checks）；
  `test_xmnpu_convtranspose.py` 新增 N=2 正向用例并修复陈旧 `diag_weight_rank3`；
  `test_xmnpu_onnx_conv_batch.py` / `test_xmnpu_onnx_conv1d_batch.py` 的 rank-4 CT N>1
  负向守卫改为正向用例。

## 2. 语义与数学

CT→conv 映射不变（权重 `[Cin,OC/G,KH,KW]` 按组 reshape→transpose→空间翻转→`[OC,ICg,KH,KW]`；
等效 Conv pad `= effK-1-pads_ct`，含 output_padding）。N>1 时**每个 batch 独立**执行
完整的 CT→conv 路径（零插入上采样 + 等效分组 Conv + bias），再把各 batch 输出拼回。
输出尺寸 `OH=(H-1)*sh+oph+dh*(KH-1)+1-pt-pb`（列方向同理），与单图一致。

## 3. 支持范围

- rank-4 NCHW、f16、常量 weights/bias、auto_pad=NOTSET（importer 解析 SAME_*）。
- N=2/3（任意静态 N）；stride>=1、output_padding、dilation、group/depthwise、
  非对称 pad、有/无 bias 全部覆盖。
- N=1 行为与改动前**逐字节一致**（零插入偏移为 0）。

## 4. 限制

- **host-only**：仅主机 `interpret` 验证；未触设备/ELF/guard/preflight/阈值/ABI。
- **下游 batch-aware 未就绪**：设备/运行时下游尚未对 N>1 CT 做 batch-aware 执行验证；
  本分支只保证主机 lowering/interpret 正确。
- **rank-3 ConvTranspose1d N>1 不支持**：显式 `E_LOWERING` fail-closed（不静默放行）。
- 输出布局：logical NCHW，physical NHWC（含 channel pad）；与现有 Conv 一致。
- 等效 Conv pads 任一侧 <0 仍拒绝；动态权重/偏置仍拒绝。
- 逐 batch 会按 N 物化上采样缓冲，plan/内存随 N 线性增长（P2 再考虑 cap/分块）。

## 5. 验证（主机，f16，atol 2e-2 / depthwise 3e-2）

参考：独立 numpy fp64 scatter-add ConvTranspose（非 Conv 参考）。

- `tools/test_xmnpu_onnx_convtranspose_batch.py`：**24/24 PASS**；最大误差
  `max_abs=0.00091064`（N=2 stride1 basic）；逐 batch 独立性 `max_abs=0/0`
  （N=2 输出与独立 N=1 运行逐位一致）。
- `tools/test_xmnpu_convtranspose.py`：**33/33 PASS**（含 N=2 正向 + 修复陈旧
  `diag_weight_rank3`：期望 `E_SHAPE_INFER` "does not match weight rank"，该检查在
  Stage A `5d7a8da` 引入、早于测试最后提交，属陈旧断言，修测试而非 lowering）。
- `tools/test_xmnpu_onnx_conv_batch.py`：**15/15 PASS**（CT N=2 `max_abs=0.003101`）。
- `tools/test_xmnpu_onnx_conv1d_batch.py`：**19/19 PASS**（rank-4 CT N=2 `max_abs=0.004964`；
  rank-3 CT 仍 fail-closed）。
- `tools/test_xmnpu_onnx_conv1d.py`：**13/13 PASS**。
- `tools/test_xmnpu_p1_conv_diagnostics.py`：**6/6 PASS**。
- `tools/test_xmnpu_ir.py`：**36/36 PASS**。
- `tools/test_xmnpu_lowering.py`：**311/311 PASS**（需临时只读链接主仓
  `models/prepared/mnist.onnx` + `models/golden/mnist.npz`，跑后删除，不提交）。
- `py_compile` 通过（lowering + 4 个测试文件）。

## 6. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_convtranspose_batch"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_convtranspose"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_convtranspose_batch.py   # 24/24
tools/mlvenv/bin/python tools/test_xmnpu_convtranspose.py              # 33/33
tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv_batch.py            # 15/15
tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv1d_batch.py          # 19/19
tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv1d.py                # 13/13
# lowering/IR 需临时链接主仓 mnist 夹具（跑后删除）：
mkdir -p models/prepared
ln -sf "/vol1/1000/DeepSeek 工作区/小米Pad项目/models/prepared/mnist.onnx" models/prepared/mnist.onnx
ln -sf "/vol1/1000/DeepSeek 工作区/小米Pad项目/models/golden/mnist.npz" models/golden/mnist.npz
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py                   # 311/311
rm -f models/prepared/mnist.onnx models/golden/mnist.npz; rmdir models/prepared
```

## 7. 未做 / 后续

- 未跑全量重型套件（按任务要求）；未做真机验证（下游 batch-aware 未就绪）。
- rank-3 ConvTranspose1d batch、动态 shape、设备执行留待后续集成轮。