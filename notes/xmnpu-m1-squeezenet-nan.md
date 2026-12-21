# squeezenet11 全 NaN 诊断与修复（task-54）

日期：2026-12-21。owner：kc-conv；协查：kc-ir（根因归因）、kc-model（本地
stage dump/复跑）。设备红线：本次诊断/修复全程纯离线，未触设备；真机需 lead
放行后用新 plan 单次验证。

## 1. 现象与归因

- 冻结 squeezenet11 真机 plan（1,133,170B / sha `34fd892c…`）rc=0、
  无 kernel fault，但 out_0 全 NaN（1000 类全 qNaN；本地 `GC.interpret`
  注入 in_0.bin 对拍 PASS）。
- kc-ir 逐层/单节点定位（`notes/xmnpu-conv-geometry.md` §9）：
  - device.log 全 qNaN 自 conv13 起；conv0..12 非全 qNaN；
  - 73 个 convSplitHW 节点中落入 task-54 unsafe 几何的只有 **conv9 与
    conv12**（均 H27 W27 C32 OC128 K3 pad1，OW=27）；
  - 链：conv9/conv12 被 stock convSplitHW 几何 bug 写坏 → conv10/11/12 +
    concat 传播异常大值 → conv13（K1 C256 OC48 13×13 safe）对 256 通道
    求和 f16 溢出/Inf-Inf → NaN 扩散全图（与 conv13 起全 qNaN 一致）；
  - conv13 单节点 PASS；conv2..6 的 K3 C16 在矩阵中安全；pool/BN 无问题。
- 根因分类：**stock convSplitHW f16 几何 bug**（不是 smem 阈值、不是 conv13
  1x1、不是 pool/BN；conv13 是 NaN 的放大/扩散点）。

## 2. 修复

已在 `tools/xmnpu_lowering.py` 实现统一规避并同步 `tools/xmnpu_convgen.py`
内部 canonical conv（详见 `notes/xmnpu-conv-width-pad.md`）：

- 对 f16 square K>1、OW>16、OW%16!=0 的 stock conv：输入右零 pad
  `delta=align16(OW)-OW`，conv 物理输出宽 `OW'=align16(OW)`，写临时
  buffer 后 `copy2d` 回写逻辑 OW 列；行带按 padded 宽重算
  `p5+p6+p7<0x80000`，不够则回退 convgen；convgen 内 canonical conv 同样
  做物理宽度 pad，并在 downsample/OC 拼装时采样逻辑列。
- squeezenet11 新 plan（`c037dece…`，1,177,202B）：conv3/6 W55→64、
  conv9/12 W27→32，stats `conv_width_pad=4`，73 个 conv 节点 unsafe=0；
  本地 compile+interpret 对拍 PASS（max_abs 0.0152433，max_ulp 328）、
  guard PASS（E_CONV_GEOMETRY=0）；kc-model post-fix stage dump 全 finite。
- resnet18_v2 同样修复（新 plan `ad2ea1cf…`，1,989,195B，7 个 conv
  width-pad，unsafe=0，local PASS/guard PASS）。

## 3. 本地证据与待办

- 本地测试/QA 全绿：lowering 58/58、convgen 43/43、conv-guard 11/11、
  preflight 21/21、guard 76/76、QA 26/26。
- **待办（历史，已于 12-22 00:40 关闭）**：lead 放行后按队列用**新 plan** 单次真机验证（`.devlock` + snake/timeout；先 resnet18_v2 再 squeezenet11），核对 device output 对照 golden；不得重试旧 plan `34fd892c…`。修复前旧 plan 仅作离线对照。

## 4. 2026-12-22 00:40 最终结论（更新，取代 §1/§3 中旧的归因/待办）

2026-12-21 20:52 的 §1 归因（conv9/conv12 OW=27 触发首版 width-pad 条件
`K>1 and OW>16 and OW%16!=0`）是**阶段性结论**。重编后 plan `ad2ea1cf…` 真机
仍 FAIL（stage3_conv1 起大错），逐层 dump 与本地 interpret 对拍（dump A–D）
把首个坏层依次定位到 stage2_conv2/stage3_conv2（K=1 stride2 padding）/stage4_conv2。
最终根因（2026-12-22 00:20–00:40 定型，详见 `notes/xmnpu-conv-geometry.md` §10–§11）：

- **stock convSplitHW 几何 bug 覆盖所有 K≥1（含 K=1 stride2 路径和 K=3 小宽度
  W≤16），凡 `OW % 16 != 0` 的 un-padded 布局都可能写坏**；旧规则
  `OW>16`/`OW<=16 and K>1 安全` 豁免不成立。squeezenet11 旧 `ca5e3591`
  中 conv15/18/21/24（K=3 pad1，W=13，C/OC 48–256）正是未 pad 残留，G2
  (un-padded H13W13C48OC192) 单节点真机 FAIL 复现（NaN），G1 (同形状
  W13→16 width-pad) PASS；G3–G5 PASS。
- **统一修复（kc-conv2，`tools/xmnpu_convgen.py` + `tools/xmnpu_lowering.py`）**：
  convgen `_plan_conv_geometry` 无条件 `if Wf % 16 != 0: width_pad=(-Wf)%16`
  （不再限 K>1/Wf>16）；lowering `_conv_width_pad_delta` 仅对非方核或
  `OW%16==0` 返回 0，其余取 `(-OW)%16`（K≥1 统一）；stride2 路径在
  width-pad 全宽上计算后按逻辑列采样写回。
- **新 plan 与真机 PASS（kc-model 队列 0036，00:41）**：
  - squeezenet11 `8629fa11…`：device **PASS**，max_abs=0.0191495 / ULP 121 /
    fail 0（GAP 169-gather + conv25 1x1 C512 OC1000 三分块路径同步验证通过，
    此前 NaN 并非 GAP/OC 分块本身）。
  - resnet18_v2 `1c7db427…`：device **PASS**，max_abs=0.0148277 / ULP 458 /
    fail 0（dense0 padded 路径通过）。
- 回归：conv_guard 11/11（kc-guard 已在 task-67 同步新规则，见
  `notes/xmnpu-guard.md`）、lowering 99/99、QA 26/26、convgen/guard 测试通过。
- 结论：task-54 关闭；旧 plan `34fd892c…`/`ad2ea1cf…` 永久弃用，新 plan
  sha 与真机证据见 `models/reports/m1_squeezenet11.json` 与
  `/tmp/xmnpu_m1_queue_0036/`。
