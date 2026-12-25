# P1 ConvTranspose（stride=1）前端到 lowering 落地

> 后续：batch N>1 主机 lowering 见 `notes/xmnpu-p1-convtranspose-batch.md`（rank-4 NCHW N>=1）；
> rank-3 ConvTranspose1d **N=1** 主机 lowering 见 `notes/xmnpu-p1-convtranspose1d.md`（Stage A，lift H=1 入 2D 路径；
> rank-3 N>1 仍 fail-closed，待下游 batch-aware）。
> 日期：2026-12-24 13:05 主机落地；14:35 CT16 真机单窗 · 实现：kc-lower（task-18）· 主机复核：kc-ir（task-19）
> · CT16 独立复核：kc-guard3（task-22）
> 状态：**主机本地 PASS（§1–§5） + CT16 f16 唯一真机单窗 PASS（§6；仅一个 16×16×16 case，性能/其它几何未测）**；
> CT16 未新增 ELF、未改 guard/设备运行时；其余 shape/stride 未上机。

## 1. 结果

- ONNX **ConvTranspose**（rank-4 NCHW、N=1、f16 计算、常量 weights/bias、**stride=(1,1)**、
  **output_padding=(0,0)**）现在可被 `import_onnx(..., verify=True)` 接收、经
  `xmnpu_lowering.lower_graph` 降到既有 Conv 路径，并由主机 `interpret` 正确执行。
- 支持：group、dilation、bias、非对称 pads、1×1/2×2/一般 KH×KW、ONNX `auto_pad`
  `SAME_UPPER`/`SAME_LOWER`（由 importer 解析为 pads 后传入；直接 IR 仍要求
  `auto_pad="NOTSET"`）。
- 不支持并给出结构化 `E_LOWERING`/`E_SHAPE_INFER`：stride≠(1,1)、
  output_padding≠(0,0)、直接 IR auto_pad≠NOTSET、负等效 Conv pads、rank≠4、
  N≠1、动态权重/偏置、权重 rank≠4 或与 [Cin, OC/group, KH, KW] 不符。
- 不改 `P0_LOWERABLE_OPS`（仍为 15 个）；`IR_OPS`/`IMPLEMENTED_OPS` 75→76
  （`EXTRA_OPS` 增 ConvTranspose，category=`conv`）。

## 2. 映射与数学

ONNX ConvTranspose 权重 `[Cin, OC/G, KH, KW]`；按组 reshape
`[G, ICg, OCg, KH, KW]` → transpose(0,2,1,3,4) → 空间两轴翻转 →
`[OC, ICg, KH, KW]`（即 Conv 权重布局），交给现有 Conv lowering/convgen。
stride=1 时与普通 Conv 的等效 padding：

```
effK_h = (KH-1)*dil_h + 1,  effK_w = (KW-1)*dil_w + 1
conv_pad = [effK_h-1-pad_top, effK_w-1-pad_left,
            effK_h-1-pad_bottom, effK_w-1-pad_right]
```

bias 原样加到输出通道。任意一侧等效 pad < 0 拒绝（等价于该 pad 超出
ConvTranspose 可表示的裁剪边界；不静默截断）。

ONNX `auto_pad` 的 SAME_UPPER/SAME_LOWER 不进入 lowering：importer 已将其解析为
具体 pads；若 pads 导致负等效 pad，lowering 仍会拒绝。直接构造 IR 时 `auto_pad`
必须为 NOTSET（否则 `E_LOWERING`），以免出现未定义语义。

## 3. 代码改动

- `tools/xmnpu_ir.py`：`EXTRA_OPS` 加 `ConvTranspose`，`OP_CATEGORY` 加 `conv`。
- `tools/xmnpu_lowering.py`：`LOWERING_OPS`/hint；`_conv_weights` 识别
  `ConvTranspose` 并完成校验、权重变换、等效 pads；`_lower_conv` 分派并复用
  现有 Conv 路径；`lower_graph` 分派 `("Conv","ConvTranspose")`。
- `tools/test_xmnpu_ir.py`：注册表计数 75→76。
- `tools/test_xmnpu_convtranspose.py`（新）：22 项，覆盖 6 组数值
  （square_asym_pads / rect_dil / group2 / 1x1_bias / k2_pad0 / SAME_UPPER /
  SAME_LOWER）与 shape/accuracy、以及 8 个诊断用例。
- 未改 `tools/xmnpu_onnx_importer.py`（`_op_ConvTranspose` 已存在，之前只是不在
  IR registry）；未改任何 ELF/guard/runner。

## 4. 验证证据（主机）

- `tools/mlvenv/bin/python tools/test_xmnpu_convtranspose.py` → **22/22 PASS**
- `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py` → **99/99 PASS**
- `tools/mlvenv/bin/python tools/test_xmnpu_ir.py` → **34/34 PASS**
- lead 独立 ORT 1.32 CPU f32 对照：12 个 SAME/形状/dilation 组合
  （stride=1）lowering+interpret 的 f16 输出，max_abs ≤ 5.99e-4，shape 全一致。
- kc-ir 只读独立复核 **PASS，建议合并**：
  - `tools/test_xmnpu_convtranspose.py` 22/22、`test_xmnpu_lowering.py` 99/99、
    `test_xmnpu_ir.py` 34/34；独立 ORT f32 vs f16 lowering max_abs
    2.45e-4–2.80e-4；8 组 SAME_UPPER/SAME_LOWER 的 pads 与 ORT 逐位一致
    （含 stride2 仅用于 importer pads 解析对照，不进入 lowering）。
  - 核对权重变换、group/dilation/bias、诊断、IR registry、P0 gate、BN 不被误融
    均正确。
  - 非阻断备注：pre-existing `xmnpu_onnx_importer.py` 的
    `w_shape[1] != w_shape[1]` 恒假条件待以后清理；`_conv_weights` 中针对 Conv 的
    BN 折叠错误文案对 ConvTranspose 不可达（`_analyze_bn` 只处理 Conv）。
- §1–§5 证据均为主机本地，无设备调用，无新 ELF/guard 变更；CT16 唯一真机单窗见 §6，
  基础回归见 `notes/xmnpu-toolchain-status.md` §71，CT16 回归见 §73。

## 5. 回归与边界

- 复现：
  ```bash
  tools/mlvenv/bin/python tools/test_xmnpu_convtranspose.py
  tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
  tools/mlvenv/bin/python tools/test_xmnpu_ir.py
  ```
- 边界：§1–§5 为本实现的主机证据；CT16 只验证 f16、3×3、stride=1、pad=1、
  C=OC=16 的唯一单窗（§6），性能/生成内核/其它几何/其它精度仍未做真机；不新增
  `P0_LOWERABLE_OPS`。stride>1、output_padding>0、动态权重、rank-3/5、N>1 仍
  拒绝。其它几何与性能须另立任务（上机前必须过 guard 与单窗守则）。
- 文档：`notes/xmnpu-lowering.md` §16、`notes/xmnpu-ir-v2.md` §4.1、
  `notes/xmnpu-toolchain-status.md` §71、`notes/xmnpu-v1-acceptance.md` 顶部更新。

## 6. CT16 真机单窗（2026-12-24 14:35，P1）

- **Case**：ONNX ConvTranspose，f16，3×3，stride=(1,1)，pad=(1,1,1,1)，C=OC=16，
  x `[1,16,16,16]` → y `[1,16,16,16]`（常量权重+bias；主机与 ORT 1.32 CPU f32
  `max_abs=0.0036273003`，atol/rtol=0.02）。冻结目录
  `artifacts/xmnpu/p1_convtranspose_static/case16x16x16_f16/`（11 文件，10 个 PINNED）。
- **Plan/runner**：plan `9388dc0e…`，仅 2 节点/1 边（stock `convSplitHW`
  `1c11d990…` → stock `DemoAddKernel` `1a7f6db2…`），5 buffers；无新 ELF、无 guard 改动。
  新 runner `tools/xmnpu_p1_convtranspose_device.py` 与 host-only 测试
  `tools/test_xmnpu_p1_convtranspose_device.py`（35/35）由 lead 编写；独立复核
  kc-guard3 PASS，报告 `notes/xmnpu-guard-review-convtranspose-ct16.md`
  （sha256 `c90df44b…`）。`--check`：guard strict PASS errors=0 waived=42
  （9 CTRL_UNCONFIRMED + 3 CTRL_UNVERIFIED + 30 SYNC_UNVERIFIED，均为既有 stock
  baseline policy），preflight targets=1/plans=1/elfs=2、unwaived=0 waived=42。
- **唯一真机窗口**：evidence
  `artifacts/xmnpu/p1_convtranspose_static/evidence_ct16_20261224_143457/`；
  单 case、attempts=1、retry=false、variant_switch=false；远端
  `/data/local/tmp/fsr4_npu/xmnpu/p1_ct16_20261224_143457`（已清理）；
  runner/adb rc=0、elapsed 0.129 s，graph launch 1.058 ms；输出 8192 B
  （sha256 `31a475ae…`）全量 NHWC→NCHW f16→f32 比较通过，max_abs 0.0036273003，
  finite、shape `[1,16,16,16]`；health before/after 均 root、boot_id
  `26dedf3e…` 不变、uptime 单调；cleanup ok、无 FROZEN.json。
- **边界**：只证明该冻结 f16 case 的编译结果可加载执行且数值在声明容差内；不证明
  stride>1/output_padding>0/rank≠4/N>1/动态权重/其它形状与精度、生成内核、性能或
  通用 ConvTranspose 真机覆盖，也不构成 Gate M2/M3。复核有 6 项 Low/Nit（cleanup
  失败时 result.error 为 None、meta.json 未纳入 PINNED、跨 timestamp 无全局 no-retry
  检查、host 侧设备操作不在 flock 内、uptime 未拒 nan/inf、File 未显式关闭），均已
  记录为已知风险；单次窗口由流程强制，不复用该 case 时间戳重跑。详见 toolchain §73。
