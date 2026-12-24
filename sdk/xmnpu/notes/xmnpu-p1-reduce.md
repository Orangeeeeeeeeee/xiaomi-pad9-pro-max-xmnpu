# P1 Reduce 扩展（Mean/Sum/Max/Min + 单轴 H/W）主机 lowering

- 日期：2026-12-24 13:48；15:40 补 ReduceProd 主机 lowering；17:09 补 ReduceProd 唯一真机单窗 PASS（Asia/Shanghai）
- 基线 HEAD：`41236bcebbdc229f210d9a701469ed8113bc939c`
- Round 21 增量基线 HEAD：`7207d41`（ReduceMean 单窗后；工作区含未提交 ReduceProd 改动）
- 工作树范围：`tools/xmnpu_lowering.py`（+104/-32）、`tools/test_xmnpu_lowering.py`（+95）；
  `notes/xmnpu-reduce-review.md`（新）；无 `xmnpu_ir.py`/importer/guard/ELF/runner 改动。
- Timeline：`tree=tree-8abd9d7e670bebba`（Round 17）；lead 实现，kc-ir 独立复核
  （Team task-20 原 PASS+MEDIUM；Team task-21 delta 复核 PASS，MEDIUM 已修）。
- 状态：**主机 lowering/interpret 验证完成（§1–§4 + §5 ReduceProd）。2026-12-24 15:14 冻结的 ReduceMean 空间 axes case、17:09 冻结的 ReduceProd 空间 axes case 各完成唯一真机单窗 PASS；其余 axes/ops/dtype 未真机。ReduceProd 单窗见 §6 与 `notes/xmnpu-p1-reduce-prod-device.md`；两轮主机 lowering 未新增 ELF/guard 规则，也不改变既有 AB2b/loop8 冻结结论**。

## 1. 支持范围

输入为 rank-4 NCHW f16 逻辑张量，物理缓冲为 NLC 对齐（`[N, H, W, Cp]`，`Cp = align16(C)`）。

| ONNX op | axes | keepdims | outer / D / inner | 输出 logical |
|---|---|---:|---|---|
| ReduceMean/Sum/Max/Min/Prod | `{2,3}` | 0 | `N / H*W / Cp` | `(N,C)`，物理 `(N,Cp)` |
| 同上 | `{2,3}` | 1 | `N / H*W / Cp` | `(N,C,1,1)` |
| 同上 | `{2}` | 1 | `N / H / W*Cp` | `(N,C,1,W)` |
| 同上 | `{3}` | 1 | `N*H / W / Cp` | `(N,C,H,1)` |

- 五个 op 统一走 `Lowerer._lower_reduce` → `xmnpu_ops.reduce(..., mode=...)`。
- `sum/mean`：`xmnpu_ops._expand_reduce` 以 `dense_f16_f32` 转 f32 后树形 `tile_add_f32`；
  `mean` 再乘 `float(np.float32(1/D))`，最后转 f16。`max/min` 为 f16 树形 `tile_max/min`
  （全负输入/零填充不参与已覆盖）。`prod` 用 f32 树形 `tile_mul_f32`（无 `1/D`），
  同样最后转 f16。
- 空 `axes` 且 `noop_with_empty_axes=1`：校验输出 shape 与输入一致后直接 alias 输入缓冲，
  不建节点，`stats["reduce_noop"]++`；空 axes 且 noop=0 按 all-axis 处理并拒绝。
- 显式拒绝（清晰诊断，无未受控异常）：缺省/全轴、其他 axes 集合、单轴 `keepdims=0`
  （会产出 rank-3 NCHW，与 P1 NLC rank-3 约定不一致）、NHWC logical view、
  rank≠4、负/非正 shape。
- 边界修复（复审 MEDIUM）：`inner > xops.MAX_DIM (65535)` 在进入 `xops.reduce` 前报
  `E_LOWERING`（TMA row-stride 限制）。H-only 的 `inner=W*Cp` 可触发（如 `[1,1024,2,64]`,
  axes={2} → `inner=65536`）；`W*Cp=65520 <= 65535` 的合法边界通过。空间 `H*W*Cp` 与
  W-only 的 `Cp` 同受此通用预检覆盖。
- 既有约束：`inner % 8 == 0` 由 `Cp` 对齐满足；`xops.reduce` 仍受其自身 TMA/长度限制。

## 2. 已知限制（未在本次实现，不静默降级）

- 未支持：任意 axes 组合、全轴 reduce、单轴 `keepdims=0`、rank-2/3/5 输入、
  NHWC logical view、f32/f64/i8/u8/fp8 输入、动态输入 shape/运行时 axes。
- 直接 IR 边界（无 ONNX importer 校验时）：重复 axes 目前经 set 去重接受；`keepdims`
  经 `int(...)` 转换（1.0/True 等价于 1）。ONNX importer 已拦截这些非法属性。
- 既有 importer 限制（未改）：`axes` 输入/属性缺失且 `noop_with_empty_axes=1` 时 ORT 视为
  identity，而 importer 归为 all-axis；若声明输出与 ORT 一致会 E_SHAPE_INFER，若声明 all-axis
  会 E_LOWERING 安全拒绝，不产出错误 plan。复核记录见 `notes/xmnpu-reduce-review.md` §5。
- 仅主机 `compile+interpret` 语义（f16 路径的 f32 模拟），不等价于真实设备性能/吞吐；
  未计算 Gate M2/M3 指标，也未扩大抗量化的 Reduce 支持。

## 3. 测试与复核

- lead 最终回归（2026-12-24，主机，`tools/mlvenv/bin/python`）：
  - `tools/test_xmnpu_lowering.py` **114 passed / 0 failed**（新增 15 个 Reduce check）
  - `tools/test_xmnpu_ir.py` **34/34**（5.71 s）
  - `tools/test_xmnpu_compile.py` **28 passed / 0 failed**
  - `tools/test_xmnpu_guard.py` **ran=209, failures=0**（7.827 s）
  - `tools/test_xmnpu_preflight.py` **ran=65, OK**（2.925 s）
  - `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（36.1 s）
- 独立复核（kc-ir，Team task-20 + task-21，只读代码，无设备）：
  - 原复核 PASS + 1 MEDIUM（H-only inner 超限导致 `SystemExit`）；修复后 delta 复核 PASS，
    无剩余阻断。
  - 独立测试：lowering 114/114、IR 34/34、guard 209/209、compile 28/28、preflight 65/65；
    numpy 对照 84/84、ORT 对照 16/16；边界探针 `[1,1024,2,64]` 返回结构化 E_LOWERING、
    `[1,16,2,4095]`（inner=65520）supported 且 run_lowered 成功。
  - 报告：`notes/xmnpu-reduce-review.md`（143 行，§1–§7），sha256
    `7de5a12b4d41a05a64e36756fa44395e0858f2b084d8f19ffeefa05234b8a671`。
- 最终文件 sha256：
  - `tools/xmnpu_lowering.py` = `bdd516940b3bffcccc812424adaaf14e71f3111147b5a2dc0f60760f227c9cfa`
  - `tools/test_xmnpu_lowering.py` = `1d53b778c722904c42fa719932265b1001424a5ee31cb534674e39b1b1823694`

## 4. 复现与关联

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_ir.py
tools/mlvenv/bin/python tools/test_xmnpu_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
```

关联：`notes/xmnpu-reduce-review.md`；`notes/xmnpu-toolchain-status.md` §72；
`notes/xmnpu-lowering.md` §17；`notes/xmnpu-v1-acceptance.md` 顶部与当前缺口；README。
设备安全：本轮全程未调用 adb / 未写设备、未改 guard/ELF/plan。

## 5. 2026-12-24 15:40 增补：ReduceProd 主机 lowering（Round 21）

- 范围：`tools/xmnpu_lowering.py` 注册 `ReduceProd`（`LOWERING_OPS`、`_lower_reduce`
  mode map、dispatch、诊断 hint）；`tools/xmnpu_ops.py` `reduce_f16` 支持 `mode=prod`，
  sum/mean/prod 统一 f32 累加，prod 用 `tile_mul_f32` 配对树（无 `1/D`），max/min 仍 f16；
  `tools/test_xmnpu_lowering.py` 将 `reduce_prod_diag` 改为 spatial `{2,3}` keepdims=1
  与单轴 W 负值两个数值用例（4 个 PASS）。
- 支持边界与既有 Reduce 一致：rank-4 NCHW f16；axes `{2,3}` keepdims 0/1；单轴
  `{2}`/`{3}` keepdims=1；空 axes+noop 恒等；其他 axes/全轴/单轴 keepdims=0/NHWC view
  仍受控 `E_LOWERING`。未新增 ELF/guard/waiver，未触设备。
- 测试（2026-12-24 15:40，`tools/mlvenv/bin/python`）：`tools/test_xmnpu_lowering.py`
  **117/117**（114→117；`tools/xmnpu_ops.py --selftest` OK）；`test_xmnpu_ir.py` 34/34、
  `test_xmnpu_compile.py` 28/28、`test_xmnpu_guard.py` 209/209、
  `test_xmnpu_preflight.py` 65/65、`artifacts/xmnpu/qa/run_local_tests.py` 26/26（34.3 s）。
- 独立复核：kc-ir（Team task-24）**PASS**，无 HIGH/MEDIUM；自写 11/11 边界探针
  （奇 D、负值、零、keepdims=0、受控负例、既有 Mean/Sum/Max/Min），报告
  `notes/xmnpu-guard-review-reduceprod.md`（78 行，sha256
  `ac2d18b95a76be75cbeb839a76e30f32a5c02b782a51d17a78c627b7cf05a629`）。
- 当前改动文件 sha256：lowering
  `b7954b18cde11064a2822c98d4bbfb701613660ccbf4a62651e66b126689beb4`、ops
  `a6e097287ba7054edb938fe3afb0744c9966496f879ecddf5cd679dec62713c1`、test
  `4a76a5c8a2b6c7202171d2a4fd2f199fd604e7ea3b835b86230667da7e201306`。
- 边界：仅主机 lowering/interpret；ReduceProd 与其它 axes/单轴模式均未真机；
  不改变既有 ReduceMean 单窗、AB2b、loop8/TMA、E1 设备结论。

## 6. 2026-12-24 17:09 ReduceProd 唯一真机单窗 PASS（Round 24）

- 冻结 case（与 Round 21 主机 lowering 语义一致）：`x [1,2,3,5]` f32
  按 f16 可表示值生成（seed 20261224 `uniform(0.7,1.3)` cast f16→f32，
  两处符号翻转），`ReduceProd` 空间 axes `{2,3}` keepdims=1 → `y [1,2,1,1]`；
  编译精度 f16（f32 累乘树，最终 f16）。仅 3 个既有 stock ELF
  （`dense_cvt.elf`/`demo_add_f32_copy.elf`/`demo_add_f32_mul.elf`）；无新 ELF、
  无 guard 规则/waiver 变化。
- 冻结产物 `artifacts/xmnpu/p1_reduce_static/case_prod_ax23_kd1_f16/`（10 文件 = 9 PINNED
  + 语义 `meta.json`）：plan 6,310 B / 17 nodes / 22 edges / 20 buffers
  sha256 `53d908ede2ba5f8b8f9e11e493e3226e2c47af5f6c3ee5aec4b641e733b71664`；
  `in_x` buffer 4,576 B（480 B f16 payload + 零填充），`v_y` buffer 4,096 B
  （仅前 32 B 为 2 个逻辑 f32 输出；runner 解包比较 32 B）；
  guard strict `errors=0/warnings=0/infos=0 waived=88`，preflight
  `targets=1 (plans=1 elfs=3) unwaived=0 waived=88`；waiver 全为 3 个 stock ELF
  baseline 的 policy-only（`no-waiver` 仍有 88 个未验证项，未增豁免）。
- host `compile+interpret`：host_y vs ORT CPU reference `max_abs=9.956955909729004e-05`
  （atol/rtol 0.02）；独立复核还验证 NumPy product vs reference = 0、ORT vs reference = 0。
- 专用单窗 runner `tools/xmnpu_p1_reduce_prod_device.py`（933 行；sha256
  `c63014fd688e4c6fb7d454adc39906e0b4873d8d7813637d224946ab7984d740`）与
  host-only 测试 `tools/test_xmnpu_p1_reduce_prod_device.py`（617 行；**35/35**；
  sha256 `1914e138f6af87fb738d583b56bb365f63054e1acc841846c5d871e07cd589eb`）。
  独立只读复核 kc-guard3（Team task-27）**PASS、无阻断**，笔记
  `notes/xmnpu-guard-review-reduceprod-device.md`（123 行；sha256
  `1e339c56036422dcd8fbaccc98bd84172096401ce01b09e976ce26b4ee5c08ff`）；7 项 LOW 非阻断
  （cleanup 顶层 error、flock 等待边界、非默认 art_dir 的 io、uptime 非有限值、远端目录
  预清理、meta 自述 SHA、open 未 close）。
- 真机唯一单窗前 lead 在持锁只读下确认：远端
  `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` sha256
  `ae37d85af7f25167094d3710db9df04b2908f7554603f44238d6fa18001cf50c`（171,072 B，
  既有已审版本）、`uid=0(root)`、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变。
- 单窗（2026-12-24 17:09:40–41，证据
  `artifacts/xmnpu/p1_reduce_static/evidence_reduce_prod_20261224_170940/`）：
  `SINGLE-WINDOW REDUCE: PASS`；`attempts=1`、`retry=false`、`variant_switch=false`；
  `out_v_y.bin` 4,096 B，前 32 B payload 与 frozen reference `ok=true`、
  `max_abs=9.956955909729004e-05`（atol/rtol 0.02）、finite；runner rc=0（adb_rc=0，
  0.114 s）；health_before/after ok，boot_id 未变、uptime 单调、root 保持；
  cleanup ok；无 FROZEN.json。`out_v_y.bin` sha256
  `21a6373dc91f867bd882a56100e49cc3b2d828822a6ab14a3e34811f2760de8c`；
  `result.json` sha256 `7af04b1b509f9f4a13da9479b325aa9d94c5c3834af66615f7d4cac1467ac387`。
- 测试/回归：runner host 35/35；lowering **117/117**、IR **34/34**、compile **30/30**、
  guard **209/209**、preflight **65/65**、robustness **40/40**、QA **26/26**
  （35.4 s）。未再重复真机窗口。
- 边界：只证明该冻结 ReduceProd（axes `{2,3}`、keepdims=1、NCHW rank-4、f16 计算）
  单窗正确；不证明其他 axes/单轴、keepdims=0、其他 dtype/rank、性能或运行期通用性；
  AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 纯 VMEM 边界
  均不变。文档索引：`notes/xmnpu-p1-reduce-prod-device.md`、toolchain §78。
