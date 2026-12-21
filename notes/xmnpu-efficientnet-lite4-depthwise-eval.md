# efficientnet_lite4 depthwise/group conv 离线评估（kc-conv2，2026-12-22 01:08）

状态：仅 /tmp 原型评估（tools/artifacts 冻结期，未修改生产代码）。

## 问题
- `models/reports/m1_efficientnet_lite4.json` 旧 report 只报首个 blocker `blocks_15::depthwise_conv2d`（E_LOWERING：convgen 16-OC chunk 仍超 0x80000）。
- ONNX 共 91 个 Conv：30 个 depthwise（`group==C==OC`、`KH==KW`）。`_build_dense_weight` 对 group 做 dense block-diagonal 展开，权重/算力 = 真 depthwise × C。
- 用 `_plan_conv_geometry`/`_plan_oc_chunks`（新 width-pad 规则，K1/小宽度均 pad）逐层判定：**13/30 必超限**：
  blocks_15（C672 K5 H14 s1）、blocks_16–20（C960 K5 H14 s1）、blocks_21（C960 K5 H14 s2）、
  blocks_22–28（C1632 K5 H7 s1）、blocks_29（C1632 K3 H7 s1）；其余 17 个可 fit（但 dense 展开代价大：前段 ~38G MACs、权重 ~70MB bin）。

## 方案（失败时 fallback，零改动已通过路径）
`/tmp/xmnpu_eff_eval/patch.py`（monkeypatch `xmnpu_convgen.lower_conv`）：
- 捕获 `convgen.ConvGenError`，仅当 `group==C==OC && C%16==0 && KH==KW && bias_f16 is None && not emit_bias`:
  对 c0=0..C-16 step 16：
  1. copy2d 从物理 `x[H,W,Cx]` 切 16 通道 → `xch[H,W,16]`（src_off=c0, src_row=Cx, dst_row=16）；
  2. `conv_f16(xch, ck, H,W,16,16, w[c0:c0+16] (oihw), KH,KW, pads/stride/dilation, group=16, C_pad=16, OC_pad=16, emit_bias=False)`（16×16 dense 对角块；内部自带 width-pad/stride/row-split）；
  3. copy2d 按像素把 ck[H,W,16] 拼回 `out[H,W,out_c]`（dst_off=c0, src_row=16, dst_row=out_c）。
  copy2d 行数上限 60000（> 时按像素分带）。bias 由 lowering 外部 `_bias_broadcast` 照旧施加。
- 每 chunk 极小：blocks_15 每条 `p5=5120,p6=512,p7=12800`，`sum=18432`；guard 几何不变量（C/OC=16、W_canon 对齐、p5+p6+p7<0x80000）满足。

## 结果（torch/numpy `GC.interpret`，`--no-report`，work 均在 /tmp）
| 策略 | plan sha256 | plan 大小 | nodes | compile | interpret | guard | golden max_abs / ULP |
|---|---|---|---|---|---|---|---|
| A 仅失败层 fallback（13/30 分块，17 层旧 dense） | `9478159999fbf840ce4da8549789cc73f7768c7c8494f5304257aeb9695c51c1` | 30,930,143 B | 38,606 | 4.89s | 5.11s | 0 err / 0 warn / 698 waived | 3.59e-4 / max_ulp 22 (nonzero 15), fail 0 |
| B 全部 30 depthwise 分块（`EFF_DW_ALWAYS=1`） | `a18da1781f5e1f25…` | 14,842,206 B | 19,491 | — | 2.12s | 0 err / 0 warn / 698 waived | 同 A（3.59e-4 / 22） |

- A 的 34,111 个 `DemoAddKernel` 节点主要来自逐行 tile/Add/Clip lowering（staging 30.9MB / 520MB runtime buffers）；真机需 auto-split（3000 节点→~13 段）且未验证。
- 复现：
  `PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python /tmp/xmnpu_eff_eval/patch.py --models efficientnet_lite4 --local-only --no-report --work-dir /tmp/xmnpu_eff_eval/work_local`
  （B：加 `EFF_DW_ALWAYS=1` 并用 `patch_always.py`、`work_local_dw`）。

## 结论/建议
- 方案 A 可解锁 efficientnet_lite4 全部 lowering（无其它 blocker），对现有已过模型/plan sha 零影响；适合作为最小 hunk 落入 `tools/xmnpu_lowering.py::_lower_conv` 的 fallback（约 60 行）。
- 方案 B 体积/速度明显更优但会改变 mobilev2/densenet121/tinyyolov2/emotion_ferplus/shufflenet 等 depthwise 模型 plan sha（需重验），是否采用由 lead 决定（可考虑 C 阈值/权重阈值折中）。

## 4. 2026-12-22 04:14 更新：修复已落盘并真机 PASS

- 生产修复（kc-conv2，`tools/xmnpu_lowering.py` mtime 01:32:54，sha256 `50796e92…`）：
  `_lower_conv` 捕获 convgen `ConvGenError`，depthwise（group==C==OC、C%16==0、
  KH==KW、Cp==Cin/OCp==OC）走 `_depthwise_conv_fallback` 16 通道分块；
  `notes/xmnpu-lowering.md` §14 有 kc-ir 记录。
- 生产 plan `38d3cee17c5f8ba95eb675a513847599924f72d5cdf82571b526442d67559005`
  （30,676,268 B）：`--local-only` PASS（max_abs 3.5898e-4 / ULP 22 / nz 15 /
  fail 0；guard 0 error、698 waived）。`test_xmnpu_lowering.py` 99/99（含 2 项
  fallback 测试）。
- **真机验证（kc-model 队列 03:28）**：同 plan sha `38d3cee1…` **device PASS**
  （device max_abs=0.0004433170 / ULP 20(nz 17) / fail 0；guard PASS）。
  证据：`models/reports/m1_efficientnet_lite4_history_device_pass_0328_38d3cee17c5f.json`
  及对应 device 现场（/tmp/xmnpu_m1_queue_*）。depthwise 16ch fallback 路径
  已在真机确认数值正确。
