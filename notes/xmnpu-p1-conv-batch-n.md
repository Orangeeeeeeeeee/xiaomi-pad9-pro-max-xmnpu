# P1 Conv batch N>1 主机 lowering（Stage B）设计与可行性

日期：2026-12-25。分支 `qwen/conv-batch-n`（基线 `ice/conv-batch-rank3 @ efa41d7`，含 Conv1d Stage A）。
**仅主机/离线**：不触设备/adb/su/NPU；不改 guard/preflight/ELF/内核库；不 push；不改变 N=1 现有行为。

## 目标

rank-4 Conv2D（f16、常量 weight/bias、静态 shape）在 **N>1**（先 N=2/3）下的主机 lowering，
复用现有 stock/convgen 几何，优先**最小分解/逐 batch 路径**；保证不静默丢 batch、不错误映射输入/输出缓冲；
未支持几何继续清晰 `E_LOWERING`。ConvTranspose N>1 维持 fail-closed。如可行再扩展 Conv1d N>1。

## 现状（Stage A 基线 efa41d7）

- `_lower_conv`（`tools/xmnpu_lowering.py:4831`）对 `N!=1` 一律 `E_LOWERING`
  （Conv：`batch N=%d not supported by single-image conv lowering`，:4853-4859；ConvTranspose 同 :4854-4856）。
- rank-3 Conv1d（NCL）已在 Stage A 支持（N=1）：lowering 内把 1-D 视为 H=1 的 2-D Conv，
  输入 lift 为 `[N,C,1,L]`、物理 NHWC `[N,1,L,Cp]`（`ncl1d` 标记）。
- 单图像 conv 发射路径（:4977-5093）：stock（`_emit_stock_conv`）/ row_split（`_row_split_conv`）/
  convgen（`CGEN.lower_conv`）/ depthwise 16 通道 chunk fallback；均按单图像 NHWC `[1,H,W,Cp]` 组织。

## 可行性结论（逐点读码核实，均主机侧成立）

**逐 batch 分解可行，且不需要改 ABI/runner/设备内核**：每个 batch 就是一次标准的单图像 conv plan op，
host `interpret` 顺序执行即可；新增的只有 batch 维的 copy2d 抽取/拼装。

1. **输入缓冲 batch-aware**：rank-4 NCHW 图输入注册为连续物理 `[N,H,W,Cp]`
   （`tools/xmnpu_lowering.py:450-454`，`bytes=N*H*W*Cp*2`），batch `n` 位于元素偏移 `n*H*W*Cp`。
   rank-3 Conv1d NCL 输入同理 `[N,1,L,Cp]`（:475-479）。→ 用 `copy2d(src_off=n*H*W*Cp)` 抽取单 batch。
2. **interpret conv 是单图像**：`tools/xmnpu_graph_compiler.py:1283-1309` 读 `xbuf[:H*W*C*Bpp]` reshape `[H,W,C]`
   跑 `_conv_ref`，无 batch 维。→ 每 batch 用独立 `[1,H,W,Cp]` scratch 作输入。
3. **copy2d 通用带偏移**：`tools/xmnpu_graph_compiler.py:1310-1329`（interpret）与 :650-758（compile）
   支持 `src_off/dst_off/rows/copy/src_row/dst_row`。→ 拼装 `copy2d(dst_off=n*OH*OW*OCp)`。
4. **缓冲定尺寸均 batch-aware**：
   - conv op 输入/输出由 `conv_node_params` 定尺寸（`graph_compiler:628-629`，单图像 in_size/out_size）。
   - copy2d 输出 `need_dst=(dst_off+(rows-1)*dst_row+copy)*elem`（:681,690-694）；末 batch 拼装把输出缓冲
     增长到 `N*OH*OW*OCp*2`。`_finish` 另对写输出的最后 copy2d 设 `out_bytes=N*H*W*Cp*2`（`lowering:5840-5867`，用 shape[0]=N）。
   - bias 走 `tile_add_f16`，`len=rows*Cp`，缓冲 `R*512*elem`（`graph_compiler:809-815`）；N>1 时 `rows=N*OH*OW`。
5. **IO 层 batch-aware**：`pack_input`/`unpack_output`/`_io_entry`（`lowering:5910+/6119+`）都用 `N,C,H,W=shape`
   构造 `[N,H,W,Cp]`，无 N==1 假设。→ 输入 staging / 输出读取无需改动。

**结论：无需改 ABI/runner/大范围内存布局；数值正确性可保证**（每 batch 与 N=1 走完全相同的 conv 路径，
新增仅 copy2d 抽取/拼装，精确无损）。

## 实现方案

1. **抽取单图像发射为 helper** `_emit_conv_image(x_buf, conv_out, H,W,Cp,OCp,KH,KW,pad, SH,SW,DH,DW,
   pt,pl,pb,pr, G, w16, w, Cin, OC, OH, OW, sym_pad, tag)`：承载现有 :4983-5091 的 stock/width-pad/row_split/
   convgen/depthwise 逻辑（把 `xr["buf"]` 换成传入 `x_buf`）。返回 mode。
2. **N==1**：调用 helper 一次（真实输入/输出缓冲），行为与现状逐字节一致（由回归套件保证不退化）。
3. **N>1（仅 Conv）**：逐 batch 循环——
   - `copy2d(xr["buf"], xin_buf, rows=H, copy=W*Cp, src_row=W*Cp, dst_row=W*Cp, src_off=n*H*W*Cp, dst_off=0)` 抽取；
   - `_emit_conv_image(xin_buf, bout_buf, ...)` 单图像 conv 到 `[OH,OW,OCp]` scratch；
   - `copy2d(bout_buf, conv_all, rows=OH, copy=OW*OCp, src_row=OW*OCp, dst_row=OW*OCp, src_off=0, dst_off=n*OH*OW*OCp)` 拼装。
   - bias：`conv_all` 拼装后 `_bias_broadcast(conv_all, bp, N*OH*OW, OCp, out_buf)` 一次；无 bias 直接拼装进 `out_buf`。
4. **ready 输出**：`self.ready[out]` 记 `N`（>1）、`logical_shape=out_shape`（batch-aware，现有 :5100-5102 已支持）。
5. **ConvTranspose N>1 / 其它未支持**：维持 `E_LOWERING` fail-closed。

## 风险 / 阻塞 / 限制

- **重构触及 N=1 发射路径**：helper 化后 N=1 也走 helper。以回归套件（conv1d 13、onnx_conv --local-only 9、
  convgen 43、phase2_combos、check-tpl 17、ir 36、lowering 311）保证不退化；若回归失败则回退到"N=1 原路径不变 +
  N>1 独立分支"的保守方案。
- **下游消费者**：N>1 Conv 输出若再喂给其它算子（另一 Conv/逐点），该算子需 batch-aware lowering——超出本次
  standalone Conv 测试范围；本 Stage 仅保证 Conv 输出为图输出（或喂给已 batch-aware 的算子）。记为限制。
- **row_split/width_pad 中间缓冲**：逐 batch 各自 scratch（命名带 batch 下标），smem 几何与 N=1 相同（逐图像判定）。
- **Conv1d N>1**：rank-3 NCL 输入已是 `[N,1,L,Cp]`，抽取/拼装按 `H=1` 同理可行；先保证 Conv2D，Conv1d 视实现简易度扩展。

## 测试计划

`tools/test_xmnpu_onnx_conv_batch.py`：N=2/3 f16 Conv2D（basic stride1/sym pad、stride、dilation、group、
asym pad），numpy fp32 Conv 参考（逐样本），经 lowered xkg IR `GC.interpret` 对拍，容差 f16（atol/rtol ~2e-2，
group/depthwise ~3e-2）；负例（ConvTranspose N>1、未支持几何）结构化 `E_LOWERING`；N=1 现有测试不退化；py_compile。

## 实现落地（本提交，2026-12-25）

**改动文件：`tools/xmnpu_lowering.py`（+77/−30）、新增 `tools/test_xmnpu_onnx_conv_batch.py`。**

1. **门禁放行 rank-4 Conv N>1**（rank-3/ConvTranspose 维持 fail-closed）：
   - `_lower_conv` batch 门禁（原 :4853-4859）：`N!=1` 时 is_ct 仍 raise；**rank1d 改为清晰诊断**
     `Conv %r: batch N=%d not supported for rank-3 Conv1d (Stage B lands rank-4 Conv2D N>1; Conv1d requires N=1)`
     （保留 `batch N=%d` 字样，conv1d 测试#7 断言不受影响）；**rank-4 Conv 落入逐 batch 分解**。
   - 输入 rank/N 门禁（原 :4864）：`xr["rank"] != 4 or (xr["N"] != 1 and (is_ct or rank1d))`——rank-4 Conv N>1 放行，
     is_ct/rank1d 的 N=1 要求不变（且已被 batch 门禁前置保证）。
2. **抽取单图像发射为 helper `_emit_conv_image`**：承载原 :4983-5091 的 stock/width-pad/row_split/convgen/
   depthwise 逻辑（`xr["buf"]`→传入 `x_buf`，scratch tag→传入 `tag`，诊断 `node.name or out`→`name`、`op`→`op`，
   no-CGEN 诊断保留 `N=%d`）。**N==1 调用 helper 一次，发射逻辑逐字节不变**（回归套件验证）。
3. **N>1 逐 batch 分解**（仅 Conv）：`conv_all=out_buf`（有 bias 则 scratch）；循环 n：
   `copy2d` 抽取 `xin_buf`（`src_off=n*H*W*Cp`）→ `_emit_conv_image` 单图像 conv 到 `bout_buf` →
   `copy2d` 拼装（`dst_off=n*OH*OW*OCp`）；末尾 `_bias_broadcast(conv_all, bp, N*OH*OW, OCp, out_buf)` 一次。
   每 batch 走与 N=1 完全相同的 conv 路径，新增仅 copy2d 抽取/拼装（精确无损），**不静默丢 batch、缓冲映射正确**。

## 测试证据（主机/离线，2026-12-25，`TMPDIR=.../.tmp_qwen_conv_batch`，`PYTHONPATH=tools`）

```bash
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_conv_batch.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv_batch.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv1d.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv.py --local-only
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_convgen.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_convgen_phase2_combos.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/xmnpu_conv_ops.py --check-tpl
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_ir.py
# 需 models/golden/mnist.npz（本地只读 symlink 主仓，不提交）
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
```

结果：
- **`test_xmnpu_onnx_conv_batch.py` 15/15 PASS**（新增）：N=2 basic（max_abs=0.0073）、N=3 basic（0.0083）、
  N=2 stride2（0.0057）、N=2 dilation2（0.0051）、N=2 asym-pad（0.0073）、N=2 depthwise/group（0.0078）、
  N=1 sanity（0.0058，不退化）；负例 conv1d N>1 / convtranspose N>1 均 `E_LOWERING` fail-closed。
  全部在 f16 容差内（atol/rtol 2e-2，depthwise 3e-2），实测最大误差 ≤0.0083。
- **回归不退化**：`test_xmnpu_onnx_conv1d.py` 13/13；`test_xmnpu_onnx_conv.py --local-only` 9/9；
  `test_xmnpu_convgen.py` 43/43；`test_xmnpu_convgen_phase2_combos.py` 1/1；`xmnpu_conv_ops.py --check-tpl` 17/17；
  `test_xmnpu_ir.py` 36/36；`test_xmnpu_lowering.py` **311/311**（需 symlink 主仓 `models/golden/mnist.npz`，
  该 worktree 默认缺此夹具，缺失时崩溃前 85 PASS——属基线夹具问题，非本次改动）。
- 未触设备/adb/su/NPU；未改 guard/preflight/ELF/内核库；未 push；未做 docs/SDK 同步。

## 支持 / 不支持（明确）

- **支持（本 Stage B）**：Conv rank-4 NCHW `[N,C,H,W]`，**N>1**（实测 N=2/3），f16，静态 shape，常量 weight(+可选 bias)；
  stride/dilation/pads（含非对称）/group/depthwise/`kernel_shape`；`auto_pad=NOTSET`。输出逻辑 NCHW、物理 NHWC `[N,OH,OW,OCp]`。
- **不支持（fail-closed，清晰 `E_LOWERING`）**：rank-3 Conv1d N>1（诊断指明 Stage B 仅落地 rank-4）；ConvTranspose N>1；
  非 NOTSET auto_pad；非常量权重/动态 shape/非 f16（沿现行）。
- **限制**：N>1 Conv 输出若再喂给其它算子，该算子需 batch-aware lowering——超出本次 standalone 范围（记为限制，
  下游集成轮处理）。Conv1d N>1 未落地（抽取/拼装按 H=1 同理可行，留作后续）。未声明 device proven；未触设备。