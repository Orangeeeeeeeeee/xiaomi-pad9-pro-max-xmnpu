# P1 布局搬运全轴补齐：Concat/Split 全轴 + Slice W 修复（Round 33，仅主机）

- 时间：2026-12-25 03:15–03:48（Asia/Shanghai）
- 基线：`80c9c26`（Round 32，工作树干净）；本轮只改 P1 lowering 与 lowering 测试，无 ELF/plan 产物变化。
- 性质：**仅主机/离线**；未触设备、ADB、guard/preflight 规则或 waiver；未新增依赖；free-beam 仅做只读复核。

## 1. 结论

本轮补齐 rank-4 NCHW 布局搬运的剩余轴：

1. **Slice W 轴修复**：旧 `_lower_slice` 的 axis=3 分支 `copy=length` 漏乘通道对齐宽度 `Cp`，
   对 C>1 或 `Cp>1` 的图会只复制每行前 `length` 字节（错误数据）。现改为 `copy=length * Cp`，
   并在调用前检查 `W*Cp` / `length*Cp` 不超过 copy2d 的 65535 行步长上限。
2. **Concat 全轴**：rank-4 从仅 axis=1 扩展到 axis=0/1/2/3（N/C/H/W）；rank-3 从 axis=1/2 扩展到
   axis=0/1/2；rank-2 axis=0/1 保持。新轴路径显式拒绝 NHWC 标记输入，避免把逻辑 NCHW 语义
   误套在物理 NHWC 缓冲上。
3. **Split 全轴**：rank-4 从仅 axis=1 扩展到 axis=0/1/2/3；rank-3 从仅 axis=2 扩展到 axis=0/1/2；
   rank-2 新增 axis=0；新增 axis 越界（`E_ATTR_VALUE`）、split 求和/shape 校验（`E_SHAPE_INFER`）、
   零尺寸分段拒绝与 W 轴 copy/stride 上限检查。
4. **复核加固**：零尺寸 Concat 改为结构化 `E_SHAPE_INFER`（不再把 `rows/copy=0` 交给 copy2d）；
   Slice axis 越界统一 `E_ATTR_VALUE`（直接 IR 不再 IndexError），Concat 越界 axis 也改 `E_ATTR_VALUE`；
   `_ensure_ready` 支持 `const_alias` 常量视图并对 `alias` 给出明确 `E_LOWERING`；`_finish` 增加
   `Cp <= MAX_DIM` fail-closed 检查（阻止 C=65535→Cp=65536 的非法 TMA stride）；Concat/Slice/Split
   统一拒绝零尺寸输入/输出。

所有新路径都按物理布局 `[N,H,W,Cp]` 使用 copy2d 行搬运，逻辑 shape/dtype 仍按 NCHW/NLC/NC；
仅主机测试通过，未做真机验证，未新增或放宽任何 guard/preflight 规则。

## 2. 语义与布局公式

- 物理缓冲统一为 NHWC（`Cp = align16(C)`）的连续字节布局；逻辑 shape 由 `ready` 元数据提供。
- `copy2d(rows, copy, src_row, dst_row, src_off, dst_off)` 中 `src_row`/`dst_row` 是字节行步长；
  行内连续复制 `copy` 字节。
- **Slice axis=3**（x `[N,C,H,W]`，out `[N,C,H,L]`，起点 `st`）：
  对每个 n 复制 H 行，`copy=L*Cp`，`src_row=W*Cp`，`dst_row=L*Cp`，
  `src_off=(n*H*W+st)*Cp`，`dst_off=n*H*L*Cp`。
- **Concat axis=0**：每输入复制 `ni*H*W` 行、`copy=Cp`，目的偏移 `off*H*W*Cp`；要求 C/Cp 一致。
- **Concat axis=2 (H)**：每 n 行复制 `hi*W` 行、`copy=Cp`，
  `src_off=n*hi*W*Cp`，`dst_off=(n*H+off)*W*Cp`；要求 N/W/C 一致。
- **Concat axis=3 (W)**：每 n 行复制 H 行、`copy=wi*Cp`，
  `src_row=wi*Cp`，`dst_row=W*Cp`，`src_off=n*H*wi*Cp`，`dst_off=n*H*W*Cp+off*Cp`；
  检查 `wi*Cp`、`W*Cp` ≤65535；要求 N/H/C 一致。
- **Split axis=0/2/3**：按 `part` 逐段切分，行步长公式与 Concat 对应轴互为逆操作；
  axis=3 要求 `part*Cp` 与 `W*Cp` ≤65535；axis=0 连续复制 `part*H*W` 行。
- **Split rank-3**：axis=0 复制 `part*L` 行；axis=1 每 n 复制 `part` 行；axis=2 沿用原 channel
  分段路径。rank-2 新增 axis=0：按行连续复制 `part` 行、`copy=Cp`。

## 3. 实现（`tools/xmnpu_lowering.py`）

- `_lower_split`（约 line 2079）：新增 axis 越界诊断；新增 rank-4 axis=0/2/3、rank-3 axis=0/1、
  rank-2 axis=0 分支；`LOWERING_OPS["Split"]` 策略文本同步。
- `_lower_slice`（约 line 2296）：修复 axis=3 的 copy 宽度为 `length*Cp`；新增 W 轴
  `W*Cp`/`length*Cp` 上限检查；`LOWERING_OPS["Slice"]` 策略文本同步。
- `_lower_concat`（约 line 2580）：rank-4 支持 axis 0..3、rank-3 支持 axis 0..2；
  新增逐轴 shape/通道布局校验和输出维求和校验；`LOWERING_OPS["Concat"]` 两处条目同步。
- `_lower_split` 现在约 line 2091；`_ensure_ready`/新增 `_materialize_const_ready` 在约 lines 753–788，
  支持 `const_alias` 常量视图物化（2D/3D/4D）与明确的 alias 报错。
- `_finish`（约 line 4165）在返回结果前检查所有 ready 值的 `Cp <= 65535`（`XOPS.MAX_DIM`），
  超限抛 `E_LOWERING`，fail-closed。
- 未改 parser/importer/passes/guard/preflight/graph_compiler/内核或 runner；无新 ELF/plan。

## 4. 测试（`tools/test_xmnpu_lowering.py`）

新增 19 个 check（约 lines 1122–1216），插在既有 `slice_ch`/`concat_ch` 后：

- Slice 的 N/H/W 轴各 1 个数值+stats check（`slice_n/h/w`，x `[2,3,4,6]`，C=3 非 16 倍数，
  `slice_ops == 1`）；
- Concat rank-4 的 N/H/W 轴（`concat_n/h/w`，每项 1 个数值 check；未新增 concat stats 断言）；
- Split rank-4 的 N/H/W 轴（`split_n/h/w`，含非均匀 `[1,3]`/`[2,4]`，数值 + `split_ops == 1`）；
- rank-3 `concat_r3_n`、`split_r3_n`/`split_r3_l`；
- rank-2 `split_r2_n`。

首轮运行（Round 33 工作树）：

```bash
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
# SUMMARY 170 passed, 0 failed
```

151 → **170**（原 151 + 19 新 check；0 failed）。

复核修复后新增 2 个负例/回归 check（约 lines 1534–1567）：零尺寸 Concat 抛 `E_SHAPE_INFER`；
`fold_constants=False` 时 Reshape 常量（const_alias）+ Slice 能成功 lower。最终：

```bash
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
# SUMMARY 172 passed, 0 failed
```

151 → **172**（原 151 + 19 新 check + 2 复核回归 check；0 failed）。

## 5. 回归

最终日志 `/tmp/round33_regress2.log`，2026-12-25 03:44–03:46，全部 rc=0
（复核前的 `/tmp/round33_regress.log` 为 170 版本，已被最终回归取代）：

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_ir.py` | 35/35 passed（5.87 s） |
| `tools/test_xmnpu_lowering.py` | **172 passed, 0 failed** |
| `tools/test_xmnpu_passes.py` | 29/29 passed（24.85 s） |
| `tools/test_xmnpu_compile.py` | 32/32 passed（5 s） |
| `tools/test_xmnpu_guard.py` | 209/209 PASS（7.798 s） |
| `tools/test_xmnpu_preflight.py` | 65/65 PASS（2.955 s） |
| `tools/test_xmnpu_robustness.py --no-write` | 40/40 PASS |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS（34.3 s） |

`models/reports/p4_robustness.json` 未写入（`--no-write`）；未触设备/ADB。

## 6. 独立复核

free-beam 只读复核完成（Timeline task `p1-layout-axes-review`，只写 `/tmp/free_eval/beam_r33/`，
报告 `/tmp/free_eval/beam_r33/review.md`，未改仓库）：

- 复核时点 lowering 170/170；随机差分：rank-4 60 组 + rank-3 40 组 + rank-2 30 组，0 失败；
  边界：`W*Cp` 65535 接受、65536 拒绝，H slice 40000 行通过、131070 行拒绝，
  split H 2×20000 行通过；公式审计未发现 q 映射/基础输出 bug。
- Medium #1（零尺寸 Concat 交给 copy2d）：已改为 `E_SHAPE_INFER` 并加入回归 check。
- Medium #2（Slice/Concat/Split 对 NHWC-ready 输入拒绝）：保持 fail-closed，属明确限制，
  未扩通用性。
- Medium #3（`fold_constants=False` 的 `const_alias` 视图）：已支持物化并加入回归 check。
- Low 项：alias 视图 `_ensure_ready` 明确报错；Slice/Concat 越界 axis 统一 `E_ATTR_VALUE`；
  `Cp > MAX_DIM` 全局 fail-closed；Slice rows>65535 的限制表述在文档中澄清（compiler 可分带）。
- 未采用 iceman（按用户最新口径）；复核残余建议（把随机差分写入仓库测试、补负例文档化矩阵）
  留待后续。

## 7. 限制与后续

- 仅主机/离线验证；所有新路径未上真机。
- 新 Concat/Split 轴路径仅支持非 NHWC 的 rank-4 NCHW / rank-3 NLC / rank-2 NC；NHWC 输入仍拒绝。
- 新路径对 W 轴（axis=3）显式检查 copy2d 行长上限（65535），但 N/H 轴以 `rows/copy` 绕过
  65535 行的路径仍依赖 `xmnpu_ops._copy2d` 现有分带/限制；`Cp > 65535` 已在 `_finish` 全局
  fail-closed；后续可统一补齐其它轴的显式诊断。
- Split 零尺寸分段仍拒绝；奇数 split/不均匀 split 已覆盖测试；`axis=-1` 在合法范围按
  `axis += rank` 归一化后支持，真正越界报 `E_ATTR_VALUE`。
- 复核残余 Low：未把随机差分 probe 纳入仓库测试；Slice 的 65535 行上限与 compiler 的 32767
  行分块阈值表述已澄清（分带使其不构成正确性约束）。
- 未扩展 arbitrary Transpose/Cast/量化布局，未改 P2/P3 冻结项和设备状态。

## 8. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_ir.py
tools/mlvenv/bin/python tools/test_xmnpu_passes.py
tools/mlvenv/bin/python tools/test_xmnpu_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_robustness.py --no-write
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```
