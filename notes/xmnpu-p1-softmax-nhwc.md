# P1 Softmax rank-4 NHWC 逻辑布局支持（Round 39，仅主机/离线）

- 日期：2026-12-25
- 范围：仅 `tools/xmnpu_lowering.py::_lower_softmax` 与 `tools/test_xmnpu_lowering.py`；
  **未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机验证**。
- 复核：free-beam 只读复核 PASS（未修改仓库）；未使用 iceman（按用户口径）。
- 基线：本地提交 `825382c`（Round 38 Pad）；本轮改动尚未提交时完成验证。

## 1. 结论

rank-4 逻辑 NHWC（`[N,H,W,C]`，物理 `[N,H,W,Cp]`）输入现在可以在 P1 lowering 中直接做
最后一轴 Softmax（`axis=3` 或 `axis=-1`），输出保持 NHWC 逻辑布局，由既有 `unpack_output`
解包为图输出。C 不需要是 16 的倍数；输出/输入的 padding 通道由既有 `softmax_f16`
打包逻辑忽略并在 `cols < cp` 时清零。NCHW rank-4 的 `axis=1` 行为、rank-2/rank-3
的既有路径保持不变；NHWC 上非最后一轴（如 `axis=1`）继续结构化拒绝。

本轮只新增图 lowering 接线与测试，**没有新增 `xmnpu_ops` 内核或 ELF**，也不是真机结论。

## 2. 背景与实现

旧实现（Round 27 加入 rank-4 支持时）只允许 rank-4 NCHW `axis=1`，并显式拒绝
`ready["nhwc"]`；当 `Transpose [0,2,3,1]` / 图输入启发式产生 NHWC 逻辑视图时，即使
`axis=3` 是通道轴也会落到 `E_LOWERING`。而 `xmnpu_ops.softmax_f16` 本身在
`tools/xmnpu_ops.py::_expand_softmax` 中就是按 `rows` × `cp` 的物理行工作、用 `cols`
计算逻辑元素数并对 padding 列清零，因此底层已经能承接 NHWC。

`_lower_softmax`（当前 line 1910）改动：

1. rank-4 输入先 `_ensure_ready(input)`；若 `ready` 带 `nhwc=True`：
   - 仅接受 `axis == 3`（`-1` 归一到 3），否则报 `E_LOWERING`，并保留
     “NHWC logical input supports last axis=3 only” 的诊断与转 NCHW 提示；
   - 检查输出逻辑 shape 等于输入逻辑 shape；检查输入 ready 记录的
     `N/H/W/C/Cp` 与逻辑 shape 一致，`Cp == align(C)`；
   - 调用 `xmnpu_ops.softmax_f16(self, input_buf, out_buf, rows=N*H*W, cols=C, cp=Cp)`，
     输出 ready 标记 `nhwc=True`、`N/H/W/C/Cp` 与 `logical_shape`；图输出由既有
     `_io_entry`/`unpack_output` 按 NHWC 逻辑布局处理；
   - 空张量（`rows<=0` 或 `cols<=0`）显式报 `E_LOWERING` “empty tensor”，避免
     展开阶段除零/空张量崩溃；`rows>60000` 的既有内核行上限继续保留。
2. rank-4 NCHW（`nhwc` 不为真）仍只接受 `axis=1`；`axis=-1` 在 NCHW 上等价
   于 `axis=3`，因此继续拒绝（不隐式改布局）。
3. rank-2 (`NC`) 只支持 `axis=1`；rank-3 (`NLC`) 只支持 `axis=2`；均与旧行为一致。
4. 模块 docstring 与 `LOWERING_OPS["Softmax"]` 策略说明补充 NHWC 末轴支持。

## 3. 测试与复核

新增到 `tools/test_xmnpu_lowering.py` 的检查：

- `softmax_r4_nhwc_accuracy`：`x=[2,5,3,4]`、`Transpose [0,2,3,1]` → 逻辑 NHWC
  `[2,3,4,5]` → Softmax `axis=3`；与 NumPy 稳定 softmax 参考比对，`max_abs<=2e-2`。
- `softmax_r4_nhwc_stats`：同一 C=5 情形检查输出逻辑 shape、`io_layout`/ready 的
  NHWC 标记与统计；padding C=5→Cp=8 的打包与清零走真实解释执行。
- `softmax_r4_nhwc_negaxis_accuracy`：C=13、`axis=-1`、Cp=16，核对负轴归一化与
  padding；误差门限 `<=2e-2`。
- `softmax_zero_rows_rejected` / `softmax_zero_cols_rejected`：空张量 `[0,4]`、
  `[2,0]` 必须以 `E_LOWERING` + “empty tensor” 拒绝。
- 旧负例 `softmax_r4_nhwc_flag_rejected`（x 被判为 NHWC 逻辑、axis=1）继续保留；
  rank-2/rank-3 与 NCHW axis=1 相关测试保留。

验证命令与结果：

- `PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py`：通过。
- `PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py`：
  **248 passed, 0 failed**。
- 额外本机随机探针（不入仓库）：24 组 `N/C/H/W`，C ∈ {1,2,5,7,13,16,17,32}，
  `axis=3/-1`，全部通过（C=1..32 覆盖 C==Cp、C<Cp、C>16 等）。
- free-beam 只读复核 PASS（报告 `/tmp/free_eval/beam_r39/review.md`，独立探针
  `/tmp/free_eval/beam_r39/probe_softmax.py`）：
  - C=1/2/5/7/13/16/17/32 的 8 个 NHWC 用例与 3 个 NCHW + rank2/rank3 用例全部通过，
    `max_abs <= 0.00028800964`；
  - NHWC axis=1 与 NCHW axis=3/-1 均结构化 `E_LOWERING`；
  - 确认 ready 元数据、shape/Cp 校验、输出 ready 与 `_io_entry`/`unpack_output` 一致，
    非 16 倍数 C 的 Cp 打包/清零正确，旧路径无回归；
  - 残余风险中的“空/零尺寸张量未显式拒绝、rows=0 可能除零”已在本轮以
    `softmax_zero_rows_rejected` / `softmax_zero_cols_rejected` 和显式 guard 修复并重测；
    其余残余风险（设备端未独立验证、真实硬件 zero-init/打包假设）属于仅主机范围的边界。

## 4. 主机回归

最终版本（含空张量 guard）日志 `/tmp/round39_regress2.log`，`OVERALL_RC=0`：

| 套件 | 结果 |
|---|---:|
| `tools/test_xmnpu_ir.py` | 35/35（约 5.88 s） |
| `tools/test_xmnpu_lowering.py` | **248/248** |
| `tools/test_xmnpu_passes.py` | 29/29（25.74 s） |
| `tools/test_xmnpu_compile.py` | 32/32 |
| `tools/test_xmnpu_guard.py` | 209/209 |
| `tools/test_xmnpu_preflight.py` | 65/65 |
| `tools/test_xmnpu_robustness.py --no-write` | 40/40 |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26（34.9 s） |

`models/reports/p4_robustness.json` 未写脏。首次复核前日志 `/tmp/round39_regress.log`（246 项）
仅作历史；最终以 `round39_regress2.log` 为准。

## 5. 限制与未做

- 仅支持 rank-4 **逻辑 NHWC** 的最后一轴（`axis=3/-1`）；不支持 NHWC 上对 H/W 的 Softmax。
- 仅支持 rank-4 NCHW `axis=1`；rank-4 其他轴仍未实现（需要 transpose/layout 方案）。
- 仅支持 fp16 内部计算/IO 约定与 f32 输入的既有 P1 约定；不新增 f32 内部计算内核。
- 空维度在 P1 Softmax 中显式拒绝（`E_LOWERING`）；`rows>60000` 仍受既有内核限制。
- 未触设备/ADB，未做真机单窗；未新增/修改 ELF、guard 或 preflight 规则。
- 未使用 iceman；free-beam 只读复核未修改仓库。

## 6. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_ir.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_passes.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_compile.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_guard.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_robustness.py --no-write
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

SDK 同步记录见 `notes/xmnpu-p1-sdk-sync-20261225-softmax-nhwc.md`。
