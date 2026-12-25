# P1 Conv：rank-3 Conv1d（NCL）host lowering（Stage A，2026-12-25）

## 范围（本提交落地）

- `ice/conv-batch-rank3`（base `1f068da`）。**仅主机/离线**，不触设备/adb/su/NPU；不改 guard/preflight/阈值/ELF/alias/内核库；不做 docs/SDK 同步；不 push。
- Stage A：`Conv` rank-3 **NCL** `[N,C,L]`（1-D）host lowering（f16、`N==1`、静态 shape、常量 weight/bias）。支持现行 2-D Conv 同口径几何：`strides`/`dilations`/`pads`（含非对称 `[begin,end]`）/`group`/`kernel_shape`/`auto_pad=NOTSET`（默认；auto_pad 仍按现行限制）。数值/输出 shape/layout/plan 均在 host lowering + graph_compiler interpret 路径验证。
- Stage B（batch `N>1`）：**未落地**。rank-4/rank-3 Conv 在 `N!=1` 仍 fail-closed（保持 `E_LOWERING`，消息含 `batch N=%d not supported by single-image conv lowering (P1 models use N=1)`）；见下文方案。

## 实现

- 文件：`tools/xmnpu_lowering.py`（host lowering）。
- 1-D 归一化（不改图语义/不插 reshape）：在 lowering 内将 Conv1d 视为 `H=1` 的 2-D Conv。
  - importer 仍保持 rank-3 Conv 语义（`tools/xmnpu_onnx_importer.py` 未改）：`_op_Conv`/shape 推导已支持 rank 3..5；输出 shape `(N, OC, OL)`。
  - `_conv_weights`：接受 rank-3 输入/weight（`Conv` weight `[OC, IC/G, K]` -> 展开为 `[OC, IC/G, 1, K]` 供 dense/convgen；`ConvTranspose` rank-3 拒绝）。1-D pads `[b,e]` 归一化为 4D `[0,b,0,e]`；strides/dilations 长度 1 归一化为 `(1,s)/(1,d)`；ConvTranspose1d 映射分支保留但整体 rank-3 ConvTranspose 仍 fail-closed（见限制）。
  - `_lower_conv`：rank-3 输出 `[N,OC,OL]` 映射 `OH=1,OW=OL`；输入必须是已注册的 NCL-lifted ready buffer（`ncl1d`），再写回 `xin=(N,C,1,L)` 供现有 Conv plan 生成；权重/bias/卷积仍走现有路径（stock/row_split/convgen/dw-chunk）。非方核 `KH!=KW`（1-D 必然）由 stock 发射门禁 `KH!=KW -> _NeedConvGen()` 路由到 `xmnpu_convgen.lower_conv`（convgen 支持 1xK/stride/dilation/pads/group）；未引入新 ELF/kernel/runtime。
  - 图输入注册：rank-3 float 输入若被 `Conv`/`ConvTranspose` 消费，按 NCL 视为 Conv1d 输入，登记为 lifted ready `rank=4, N,H=1,W=L,C,Cp, logical_shape=(N,C,1,L), ncl1d=True, ncl_logical_shape=(N,C,L)`，物理 bytes=`N*1*L*Cp*2`（NHWC `[N,1,L,Cp]`）；非 Conv 消费者的 rank-3 输入保持原 NLC `[N,L,C]` 行为不变。
  - `_io_entry`/ready：`ncl1d` rank-3 输出/输入 IO layout 记为 `logical_layout=NCL, logical_shape=[N,C,L], physical_layout=NHWC, physical_shape=[N,1,L,Cp]`；内部 ready 保留 4D 物理形状 + `ncl1d/ncl_logical_shape` 标记，避免影响其他 rank-3(NLC) 算子。
- 数值：f16 计算（现有 conv lowering/convgen/stock/graph_compiler interpret 语义）；numpy fp32 参考对拍（见测试容差）。

## Stage B（N>1）现状与方案（未落地）

- 现状：`_lower_conv` 对 `N!=1` 仍 `E_LOWERING("batch N=%d not supported...")`；rank-4 与 rank-3 均一致。现有 plan ops/emit 路径按单图像 NHWC buffer（`N==1`）组织，conv/row_split/convgen/copy2d 偏移与 `interpret_graph` 输入 staging 均以单 batch 假设工作。
- 若要安全支持 N>1：需显式按 batch 维拆分/循环（每个 N 独立 NHWC 缓冲与 conv plan，或在 convgen/emit 层引入 batch stride 且逐 batch 绑定/校验 buffer 大小）；同时更新 `pack_input`/`_io_entry` 的物理字节与 N 维布局、以及所有依赖 `N==1` 的 guard（row_split/width_pad/copy2d rows 计算）。因涉及 plan ABI/内存布局与多处 N==1 假设，本 Stage A 不做半成品扩展；保持清晰 fail-closed。

## 测试与证据（主机/离线，2026-12-25）

命令（worktree 根，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_conv_geometry`，`PYTHONPATH=tools`）：

```bash
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_p1_conv_diagnostics.py tools/test_xmnpu_onnx_conv1d.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv1d.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_p1_conv_diagnostics.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_convgen_phase2_combos.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_convgen.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_ir.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/xmnpu_conv_ops.py --check-tpl
# 需 models/prepared + models/golden/mnist.npz（本地只读 symlink 主仓，不提交）
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv.py --local-only
```

结果：
- `test_xmnpu_onnx_conv1d.py` **13/13 PASS**（新增）：basic k3/pad1、stride2、dilation2、asym pad、depthwise/group=4、k=1 numeric+shape/layout；`N>1` -> `E_LOWERING batch N=2`；`ConvTranspose` rank-3 -> `E_LOWERING rank-3 NCL output unsupported`。
- `test_xmnpu_p1_conv_diagnostics.py` **6/6 PASS**（rank-3 用例更新为 ConvTranspose1d 仍 fail-closed；rank-5/N=2/f32/f64 断言保持）。
- `test_xmnpu_lowering.py` **311/311 PASS**；`test_xmnpu_ir.py` **36/36 PASS**；`test_xmnpu_convgen.py` **43/43 PASS**；`test_xmnpu_convgen_phase2_combos.py` **1/1 PASS**；`xmnpu_conv_ops.py --check-tpl` **17/17 PASS**；`test_xmnpu_onnx_conv.py --local-only` **9/9 PASS**。

## 支持 / 不支持（明确）

- 支持（本 Stage A）：Conv rank-3 NCL `[N,C,L]`，`N=1`，f16，静态 shape，const weight(+可选 bias)；stride/dilation/pads（非对称）/group/depthwise/`kernel_shape` 长度 1；`auto_pad=NOTSET`（按现行）。输出/layout：逻辑 NCL、物理 NHWC `[N,1,L,Cp]`。
- 不支持（fail-closed）：`N>1`（rank-3/rank-4）；ConvTranspose rank-3；非 NOTSET auto_pad（沿现行）；非 f16/dynamic shape/非常量权重/非 Conv 的 rank-3 语义变更（保持原 NLC）；device/kernel/ELF/guard/preflight 变更。
- 未声明 device proven；未触设备。
