# P1 Softmax rank-4 通道轴（NCHW axis=1 / -3）主机 lowering

> 最后更新：2026-12-24 17:50（Asia/Shanghai）
> 范围：`tools/xmnpu_lowering.py::_lower_softmax`、`tools/test_xmnpu_lowering.py`
> 独立只读复核：`notes/xmnpu-softmax-rank4-review.md`（kc-ir，Team task-28/29）
> **仅主机 lowering/interpret；未生成新内核/ELF，未改 guard/preflight，未触设备。**

## 1. 背景与结论

此前 `Softmax` 仅支持 rank-2 `[N,C]` 与 rank-3 `[N,L,C]` 的最后一轴（物理上为连续 C 通道）。
本轮补齐 ONNX rank-4 逻辑 NCHW 的**通道轴** `axis=1`（等价于归一化后的 `axis=-3`）：
物理缓冲仍为 NLC `[N,H,W,Cp]`，通道 C 连续且每行 `Cp=align(C)` 对齐，可直接复用既有
`xmnpu_ops.softmax_f16`，无需新内核/ELF/guard 规则。

- 支持：rank-2/rank-3 最后一轴（语义与实现未变）；**rank-4 NCHW axis=1（及 -3）**，
  `N,H,W` 任意，`C` 可为非 16 对齐（物理 `Cp=align16(C)`）。
- 拒绝（`E_LOWERING`，带 op/node/清晰文案）：rank-4 非 channel 轴（如 axis=3/-1 的 W）；
  rank-4 带有 NHWC-flag 的输入视图；其他 axes/秩；rows>60000。
- 未改 ONNX importer / IR 注册 / guard / preflight / 内核库；没有新增 ELF 或设备结论。

## 2. 实现（`tools/xmnpu_lowering.py`）

`_lower_softmax`：

1. 对输出形状 `out_shape` 计算 `rank`：
   - rank-2：`rows=N, cols=C`；
   - rank-3：要求归一化 axis=2，`rows=N*L, cols=C`；
   - **rank-4（新增）**：要求归一化 axis=1，`rows=N*H*W, cols=C`；
     否则 `E_LOWERING`，提示物理 NLC 只有 C 连续，非通道轴需显式 transpose。
2. `rows>60000` 统一报 `E_LOWERING`（Softmax 行上限）。
3. `cp=align(cols)`；调用 `_operand_ready_same(node, input, out_shape, cp)` 取得 ready 输入，
   **然后检查 `r.get("nhwc")`**：为真即 `E_LOWERING`（这是 kc-ir 复核发现并修复的 MEDIUM；
   防止 NHWC 逻辑视图被当作 NCHW 静默按 C 归一化）。
4. 调用既有 `xmnpu_ops.softmax_f16(self, r["buf"], out_buf, rows=rows, cols=cols, cp=cp, dtype="f16")`；
   `out_buf` 通过 `_out_buf(out)` 创建并最终由 `_finish` 扩大到完整物理输出尺寸。
5. 写入 `self.ready[out]`：`rank, N, C, Cp, logical_shape, H, W`（rank-4 的 H/W 取自
   `out_shape[2]/out_shape[3]`）；输出为 NCHW 逻辑布局，不带 `nhwc`。

固定参数/依赖不变：`xmnpu_ops.softmax_f16` 用 f32 max/exp/sum 计算并输出 f16，
`rows=N*H*W`、`cols=C`、`cp=align16(C)`；无新内核、无 guard 变更、无设备操作。

## 3. 复核与修正

- Team task-28（kc-ir 只读）：主功能 PASS；独立 probe 17/17（C=7/1/17、axis=-3、
  下游 ReduceMean + Conv1x1、rank2/rank3、rows 60000/60200 边界、READY metadata）。
  发现 **MEDIUM**：合法 ONNX 反例
  `x=[1,8,8,8]` + dead `Transpose(perm=[0,3,1,2])` 触发 NHWC 输入启发式，再
  `Softmax(x, axis=1)`；立方形状使 `(N,H,W,Cp)` 检查通过，旧代码按 C 归一化且输出
  丢掉 `nhwc` 标记，host 解包后静默错误（max_abs 0.26595）。
- 修复：取得 ready 输入后检查 `r.get("nhwc")`，报 `E_LOWERING`
  （“NHWC logical input view is not supported for rank-4”），不让 NHWC 视图进入通道
  Softmax；新增仓库负例 `softmax_r4_nhwc_flag_rejected`。
- Team task-29（Delta）：PASS，MEDIUM 关闭。原反例现报 `E_LOWERING`；NCHW
  `[2,7,3,4]` 仍正常（max_abs 2.91e-4、softmax_ops=1）；旧 rank2/3 路径无回归。
  审查笔记最新 sha256：`ecf4a3925a7576267d51fb6049d6e98602feefac62998ea20330bb272571452e`。

## 4. 测试与回归（2026-12-24 17:45，主机/离线）

- `tools/test_xmnpu_lowering.py`：**122 passed / 0 failed**（原 117；新增 5 checks）：
  - `softmax_r4`：`[2,7,3,4]` axis=1，非 16 对齐 C，对比参考全部有限、max_abs≤1e-3；
  - `softmax_r4_c1`：`[1,1,3,2]` axis=1，C=1 输出全 1；
  - `softmax_r4_axis_neg3`：`[1,5,2,2]` axis=-3 与 axis=1 等价；
  - `softmax_r4_axis3_rejected`：`E_LOWERING`（非通道轴）；
  - `softmax_r4_nhwc_flag_rejected`：上述 NHWC-flag 反例 `E_LOWERING`。
- 回归：`test_xmnpu_ir.py` 34/34；`test_xmnpu_compile.py` 30/30；`test_xmnpu_guard.py`
  209/209；`test_xmnpu_preflight.py` 65/65；`test_xmnpu_robustness.py` 40/40；
  `artifacts/xmnpu/qa/run_local_tests.py` **26/26**（35.7 s）。
- 无设备/ADB 操作；无新 ELF、无 guard/preflight/内核改动。

## 5. 边界与后续

- **仅此主机扩展**：rank-4 NCHW `axis=1/-3` 的 Softmax 主机 lowering/interpret 数值与
  诊断；没有真机窗口/设备结论。
- 拒绝：rank-4 非 channel 轴（H/W，例如 axis=3 或默认 axis=-1 归一化后为 3）；
  rank-4 的 NHWC-flag 逻辑输入；NHWC 张量的任意逻辑视图；rank≠2/3/4；
  rows>60000。
- 未变：rank-2/rank-3 最后一轴语义；物理 NLC padding `Cp=align16(C)`（padding 通道
  不参与归一化）；未实现任意轴、rank-5、f32/i8/fp8 通用 Softmax 或通用 axes 归约。
- 后续可在独立任务中评估其它轴/NHWC 逻辑视图的显式 transpose lowering（需新 IR/布局
  合同与 guard 检查），或评估真机 Softmax（届时另行入册与单窗）。

## 6. 文件与文档

- 代码：`tools/xmnpu_lowering.py`（Softmax rank-4 分支 + NHWC guard）、
  `tools/test_xmnpu_lowering.py`（5 checks）。
- 文档：`notes/xmnpu-lowering.md` §18、`notes/xmnpu-toolchain-status.md` §79、
  `notes/xmnpu-v1-acceptance.md` 17:50 更新注与 §0 行、`README.md`。
- 独立复核：`notes/xmnpu-softmax-rank4-review.md`（含 Delta）。
- SDK：见同步记录 `notes/xmnpu-p1-sdk-sync-20261224-softmax-r4.md`。
