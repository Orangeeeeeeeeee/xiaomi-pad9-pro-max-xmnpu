# convSplitHW f16 几何规避：lowering/convgen 宽度右 pad + 逻辑输出 slice（task-54）

日期：2026-12-21。写范围：kc-conv。关联：`notes/xmnpu-conv-geometry.md`
（kc-ir 设备探针矩阵/根因，task-54）、`notes/xmnpu-m1-squeezenet-nan.md`。

## 1. 背景与判据

kc-ir 真机矩阵（`notes/xmnpu-conv-geometry.md`）证明 stock `convSplitHW`
（f16）在部分几何下会写坏输出 tile，且与 smem 无关：

- 已验证两组 bug：
  - **几何 bug（task-54）**：f16 K>=3、OW>16、OW%16 not in (0,)（且 C/OC>=32
    时已观察），PASS ⇔ K=1 / OW<=16 / OW%16==0（矩阵另见 OW%16∈{13,14,15}
    个别 PASS，保守守卫仍拒绝）；C==16 或 OC==16 的样本全 PASS。
  - **smem 限制（task-47）**：p5+p6+p7 < 0x80000；超限坏前几行；已由
    lowering `_stock_conv_fits`、GC `_conv_mem_check`、convgen `_conv_mem_ok`
    三处守卫纳入 p7。
- kc-ir task-54 结论：squeezenet11 冻结 plan 的 conv9/conv12
  （H27 W27 C32 OC128 K3 pad1，OW=27）落入 unsafe 几何 → 污染 → conv13
  （K1）channels 溢出/Inf-Inf → NaN 扩散；resnet18_v2 stage1_conv0
  （H28 W56 C64 OC64 K3 pad1，OW=56）同样命中。
- 规避方案（lead m11285 批准、kc-ir 建议）：对 kc-conv lowering 生成的
  f16 stock conv，输入**右侧零 pad** `delta=align16(OW)-OW`（物理
  `W'=W+delta`, `OW'=OW+delta`）使 conv 物理输出宽 `OW' % 16 == 0`；conv
  写临时输出后 `copy2d(rows=OH, copy=OW*OCp, src_row=OW'*OCp,
  dst_row=OW*OCp)` 回写逻辑列。右侧零 pad 不改变逻辑输出列 0..OW-1。
  行带需按 padded 宽度重算 `p5+p6+p7<0x80000`；仍不行回退 convgen。

## 2. 实现（仅 kc-conv 写范围）

### 2.1 `tools/xmnpu_lowering.py`

- 新增 `Lowerer._conv_width_pad_delta(OW, KH, KW)`：当 `KH==KW`、`KH>1`、
  `OW>16` 且 `OW%16!=0` 时返回 `(-OW)%16`；否则 0。保守对全部这类
  square conv 触发（包含 C/OC==16 的安全样例，保证不产生任何 unsafe
  节点；后续可按矩阵白名单优化）。
- `_lower_conv` 在原有 `SH==SW==DH==DW==1 and sym_pad` 分支内：
  1. `delta>0` 时先判断 padded 宽度是否可放 stock（`_stock_conv_fits(H,
     W+delta, Cp, OCp, KH, KW, pad)`）或行带（逐 `r` 找 fits，并检查
     `n_bands*w16.size*2*2 <= 40MB`，与 `_row_split_conv` 一致）；
  2. 可行：`cwidth_*` 零 scratch ← `copy2d(xr["buf"] → pad_x, rows=H,
     copy=W*Cp, src_row=W*Cp, dst_row=W'*Cp)`（右 delta*Cp 为零初始化）；
     `convphys_*` 临时输出；direct 调 `_emit_stock_conv(pad_x,...,H,W',...)`，
     否则 `_row_split_conv({"buf": pad_x}, ..., H, W', ..., OH, OW', phys_out)`；
     成功后 `copy2d(phys_out → conv_out, rows=OH, copy=OW*OCp,
     src_row=OW'*OCp, dst_row=OW*OCp)`；
  3. 若 padded 宽度 stock/row_split 都不行则 `mode=None` 进入 convgen，
     **绝不**对 unsafe 未 pad 的宽度调用 stock；
  4. `delta==0` 保持原 stock/row_split 路径；bias 仍由 `_bias_broadcast`
     在 slice 后加（conv_out 逻辑宽 OW）。
- stats 新增 `conv_width_pad`，notes 记录
  `Conv %r: width-padded W=...->... (OW=...->...) and sliced ...`。
- 相关既有代码：`_stock_conv_fits`（p5+p6+p7<0x80000）、`_row_split_conv`
  （band 拷贝/回写）、`_copy2d`（copy 单位是元素，GC 自动按 ≤512 切段）。

### 2.2 `tools/xmnpu_convgen.py`

convgen 的 canonical full-res conv 也是 stock convSplitHW（输入
`W_canon`/输出 `W_full`），stride>1/depthwise/group 等路径同样会命中几何
bug，故在 `_plan_conv_geometry` 内统一做物理宽度 pad：

- `Wf = W2 - K + 1` 为逻辑 full-res 输出宽（sanity 对 `OW` 不变）；
  当 `K>1 and Wf>16 and Wf%16!=0` 时
  `width_pad=(-Wf)%16`，`W_conv=Wf+width_pad`，
  `W_canon=W2+width_pad`。
- geometry 字段：`W_canon`/`W_full`/`xpad_bytes`/`full_bytes` 均变为
  **物理**宽度（下游 xpad、行带、OC chunk 拼装、full buffer 行 stride、
  downsample 全用物理 Wf）；新增 `W_canon_logical`、`W_full_logical`、
  `width_pad`；`exec_macs`/`expansion_ratio` 按物理 conv 计算。
- 逻辑语义：xpad 右 delta 列零填充；full buffer 物理行宽 `W_conv`；
  downsample（copy2d 起点 `ox*sw`、`src_row=sh*W_conv*OCpad`）只采样
  逻辑列 0..Wf-1 / 0..OW-1，右 padding 列被丢弃，输出 shape/逻辑值不变。
- 现有 `_conv_mem_ok`/`_plan_row_chunks`/`_plan_oc_chunks` 均用
  `g["W_canon"]`/`g["W_full"]` 物理宽度重算 p5/p6/p7，保持 `<0x80000`。

### 2.3 测试与脚本

- `tools/test_xmnpu_lowering.py` 新增 6c：
  `conv_width_pad_accuracy`、`conv_width_pad_stats_and_guard`（H8 W20 C32
  OC32 K3 pad1 → 1 个 padded stock conv 节点 + 1 个 `conv_width_pad`，
  `xmnpu_conv_geometry.check_convsplit_geometry` 全 safe）、
  `conv_width_pad_safe_no_pad`（OW13≤16 不触发 pad）。
- `tools/test_xmnpu_convgen.py` 原有 43 项通过（mobilenet depthwise stride2、
  Lowerer 集成等）；本地额外 synthetic 验证见下。
- 审计脚本：`artifacts/xmnpu/pad_diag/verify_plans.py`（解析 plan 的
  convSplitHW 节点并检查 `xmnpu_conv_geometry`）；模型 local-only 产物在
  `/tmp/xmnpu_pad_res/resnet18_v2/`、`/tmp/xmnpu_pad_sq/squeezenet11/`。

## 3. 本地验证结果（2026-12-21 20:42–20:50，无设备）

### 3.1 端到端模型本地编译/interpret/guard

`tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models <id> --local-only
--work-root <dir> --no-report`（工作目录外的新 plan；未触设备）：

| 模型 | status | 新 plan sha256（前16） | plan bytes | local max_abs / max_ulp | guard |
|---|---|---|---|---|---|
| resnet18_v2 | pass | `ad2ea1cf4ff7e4fb` (全 `ad2ea1cf4ff7e4fb66641590dee1b7f6644738584a7a56e70c6ab6d8425d2fd1`) | 1,989,195 | 0.0148277 / 444 | pass errors=0 waived=608 |
| squeezenet11 | pass | `c037dece7d4654d4` (全 `c037dece7d4654d428a23144943818a1a6ee36b8efa8b48a330d2d8e62688098`) | 1,177,202 | 0.0152433 / 328 (nz 60) | pass errors=0 waived=586 |

- 两者 gate 均 atol/rtol=0.02、fail_count=0；kc-model 独立复跑一致，
  resnet stats `conv_width_pad=7, emitted=894, copy2d=62`；squeeze
  stats `conv_width_pad=4 (conv3/6 W55→64, conv9/12 W27→32),
  emitted=358, copy2d=40`。
- 计划审计（`verify_plans.py`）：
  - resnet：238 个 convSplitHW 节点，unsafe=0；stage1_conv0 C64 OC64 K3
    pad1 的 conv 节点为 H23 W64 / H16 W64（行带后物理宽 64，p5+p6+p7 最大
    518144 < 0x80000）。
  - squeezenet：73 个 convSplitHW 节点，unsafe=0；conv9/12 为
    H27 W32 C32 OC128 K3 pad1（OW 27→32，p5=89088 p6=221184 p7=73728，
    sum=384000）；conv3/6 C16 也保守 pad W55→64。
- Guard CLI（ELF root 指向工作目录内 elfs）：
  `xmnpu_guard.py plan --elf-root <work> <plan>` 两者均
  `PASS (strict=True errors=0 warnings=0 waived=293/304)`，无
  `E_CONV_GEOMETRY`（kc-guard task-57 non-waivable 守卫）。
- squeezenet 新 plan 与冻结真机旧 plan（1,133,170B / `34fd892c…`）不同
  属预期：padding 额外 copy2d/输入 buffer 以及 20:22 后 pool/z0 等结构
  变化；**旧 plan 不再复测**，新 plan `c037dece…` 作为后续真机/对拍版本。
- kc-model post-fix stage dump：`/tmp/xmnpu_m1_squeeze_dump/postfix/`
  （65 个 stage npy + 824 buffer bin + manifest，relu9/relu12/pool2/
  conv9/conv12 全 finite）；`pre_fix/` 实际也是落盘后同 `c037` plan，以
  `postfix/` 为准。

### 3.2 测试回归

- `tools/test_xmnpu_lowering.py`：58/58 PASS（原 55 + 新 3 项）
- `tools/test_xmnpu_convgen.py`：43/43 PASS
- `tools/test_xmnpu_conv_guard.py`：11/11 PASS
- `tools/test_xmnpu_preflight.py`：21/21 PASS
- `tools/test_xmnpu_guard.py`：76/76 PASS
- `artifacts/xmnpu/qa/run_local_tests.py`：26/26 PASS (35.2s)
- 额外 synthetic lowering（`artifacts/xmnpu/pad_diag/synth_pad_test.py`）：
  resnet H28 W56 C64→64 K3 p1（rows 2 bands，padded/guard safe，max_abs
  0.001953）、squeeze H27 W27 C32→128 K3 p1（max_abs 0.001953）、H13 W13
  C16→16 K5 p2（无 pad，max_abs 0.000977）、depthwise H28 W28 C96→96 K3
  p1 s2 g96（走 convgen，最大 abs 0.000488；convgen 内部也 pad 到
  safe W）。

## 4. 未决/待办

- **真机验证待 lead 放行**（设备根正常；kc-model 已申请队列
  resnet18_v2 → squeezenet11，用 `.devlock` + timeout + 单次执行新
  plan；不得重试旧 plan）。本 notes 的本地结果不等同真机通过。
- squeezenet 全 NaN root cause（conv9/conv12 → 传播 → conv13 K1 溢出）
  见 `notes/xmnpu-m1-squeezenet-nan.md`；修复后真机预期恢复 finite，
  但最终以真机 output 对拍为准。
- 后续可优化：C==16/OC==16 等矩阵已验证 safe 的几何可跳过 pad（当前
  保守全 pad，增加少量节点/plan 体积）；K=2 等未矩阵覆盖的 geometry
  继续保守 pad；convgen 的 `_plan_row_chunks` 报错文本仍写 `W_canon`
  （现在是物理宽，语义一致）。i8 stock conv 不在本次矩阵覆盖范围。
