# P1 ReduceProd 主机 lowering 独立复核（Team task-24）

- 日期：2026-12-24
- 复核者：kc-ir（独立只读复核；唯一写入本笔记）
- Timeline：`tree=tree-26132a99ff3de43e`；Team task `task-24`（rev1→2 claim→complete）
- 基线 HEAD：`7207d41`（工作区含 lead 未提交的 ReduceProd 改动）
- 范围：仅主机/离线。未触设备/adb，未改工具/测试/其它笔记，未 commit，未改 guard/ELF/冻结 plan。

## 结论

**PASS（无 HIGH/MEDIUM 阻断；建议合入）。** ReduceProd 在 rank-4 NCHW f16 主机 lowering 上数学与数值正确，
边界（奇 D、负值、零、keepdims=0、axes {2,3}/{2}/{3}）与 numpy f32 参考一致；不支持形状给出受控
`E_LOWERING` 诊断；既有 ReduceMean/Sum/Max/Min 未回归。

## 复核对象（工作区未提交）

| 文件 | sha256 | 说明 |
|---|---|---|
| `tools/xmnpu_lowering.py` | `b7954b18cde11064a2822c98d4bbfb701613660ccbf4a62651e66b126689beb4` | `LOWERING_OPS["ReduceProd"]` L141；`_lower_reduce` docstring L1708、mode map L1720-1722；dispatch L3676-3677；错误 hint L3732 |
| `tools/xmnpu_ops.py` | `a6e097287ba7054edb938fe3afb0744c9966496f879ecddf5cd679dec62713c1` | mode 校验 `sum|mean|prod|max|min` L550-551；`use_f32` L555；`_reduce_flat_rows` L419、`_reduce_rows_inner` L498 用 `tile_mul_f32`；selftest L1461/1463 |
| `tools/test_xmnpu_lowering.py` | `4a76a5c8a2b6c7202171d2a4fd2f199fd604e7ea3b835b86230667da7e201306` | L771-799 两个 ReduceProd 数值用例（spatial keepdims=1 与单轴 W 负值 keepdims=1） |

- 工作区 diff 快照：`/tmp/kc_rprod_review/reviewed.diff` sha256 `ad65a4de86401649b60d0e900aa1d66a83cd2ab2ec45e86d9b2c72f6121e36f6`。
- 只有上述 3 个工具/测试文件被修改（`git status --short` 确认），本复核未触及它们。

## 实现核对

1. **注册与调度**：`ReduceProd` 进入 `LOWERING_OPS`（category=reduce，strategy 说明 f32 乘积累加）；`_lower_reduce`
   mode map 增 `"ReduceProd": "prod"`；dispatch 将 `ReduceProd` 与 Mean/Sum/Max/Min 一并送入 `_lower_reduce`。
   中文/hint 支持列表已加入 `Prod`。`xmnpu_ir.py` 已有 `ReduceProd`（EXTRA_OPS/OP_CATEGORY，未入 P0_LOWERABLE_OPS），
   本次未改 IR。
2. **形状/semantics**：支持 rank-4 NCHW f16 物理 buffer，axes `{2,3}`（keepdims 0/1）与单轴 `{2}`/`{3}`
   （仅 keepdims=1）；其余 axes 或单轴 keepdims=0 抛 `E_LOWERING`（实测见下）。`use_f32` 对 prod 为真：
   `dense_f16_f32` → pairwise `tile_mul_f32` 树 → `dense_f32_f16`（f16 RNE 输出）；mean 仍为 f32 和 × `f32(1/D)`，
   sum/mean/prod 语义互不干扰。D==1、奇 D（tail 合并）路径均按 pairwise 结合；无静默降级或越界。
3. **相邻 op 未回归**：ReduceMean/Sum/Max/Min 的调度、work 构建与诊断未变；空 axes+`noop_with_empty_axes=1` 恒等逻辑未改
   （由现有 lowering 测试覆盖）。本次未新增 ELF/guard 条目。

## 独立命令与结果

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/xmnpu_ops.py tools/test_xmnpu_lowering.py   # rc=0
tools/mlvenv/bin/python tools/xmnpu_ops.py --selftest        # rc=0, "xmnpu_ops selftest: OK"
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py         # rc=0, "SUMMARY 117 passed, 0 failed"
tools/mlvenv/bin/python /tmp/kc_rprod_review/probe_rprod.py  # rc=0, 11/11 PASS
```

- 日志：`/tmp/kc_rprod_review/lowering.log` sha256 `491d9b9287d58542cf70eec5cb213340d9b9689431d2305a7eaf2bd1028160c2`；
  `ops_selftest.log` sha256 `3d579b37cfa9ef581292511213b606dbc9f03e0b72a5815e982486414d18a239`；
  `probe_rprod.log` sha256 `026e82c3e68a632bfd2a817266a8052f1e83bad10c30643446b89bcfe16a6ddf`。
- 探针脚本：`/tmp/kc_rprod_review/probe_rprod.py` sha256 `ddf503fd1704684a86321c757b1e47e9059c7b78cf878e66f97c88f80270c4d4`（固定 `np.random.default_rng(20261224)`）。

### 探针矩阵（ReduceProd，numpy f32 参考；`max_rel` 为相对 max(1,|ref|)）

| 用例 | 形状 / axes / keepdims | 结果 | 误差/备注 |
|---|---|---|---|
| `spatial_k1_odd51` | [1,2,3,17] / {2,3} / 1（D=51 奇） | PASS shape [1,2,1,1] | max_abs 7.77e-15 |
| `spatial_k0_even` | [1,3,4,6] / {2,3} / 0 | PASS shape [1,3] | max_abs 2.56e-08 |
| `w_odd_neg` | [1,2,3,5] / {3} / 1（D=5 奇，全负） | PASS shape [1,2,3,1] | max_abs 8.72e-04；符号保持（neg_ok=True）；f16 RNE 误差 |
| `h_mixed_zero_rows` | [1,2,3,5] / {2} / 1（含整行 0、混合符号） | PASS shape [1,2,1,5] | max_abs 0 |
| `spatial_zero` | [1,2,3,17] / {2,3} / 1（含 0 元素） | PASS shape [1,2,1,1] | max_abs 0；输出全 0 |
| `diag_single_nokeep` | axes [3], keepdims=0 | PASS 受控拒绝 | `E_LOWERING`（keepdims=1 hint） |
| `diag_bad_axes` | axes [1,2], keepdims=1 | PASS 受控拒绝 | `E_LOWERING`（unsupported axes） |
| 回归 ReduceSum/Mean/Max/Min | [1,2,3,5] / {2,3} / 1 | 4/4 PASS | 相对 f16 参考最大 6.1e-4，reduce_ops=1 |

## 发现/风险

- **HIGH/MEDIUM：无。**
- **LOW（既有 host 仿真噪声，非本 diff 引入）**：探针与 `test_xmnpu_lowering.py` 日志均出现
  `tools/xmnpu_dense.py:130 RuntimeWarning: overflow encountered in cast` 及
  `tools/xmnpu_graph_compiler.py:1295` 的 overflow/invalid value 警告；来源是 host `interpret` 对 dense 512 元素
  块读入 `0x55` 填充/未清零 padding 的 f32→f16 转换（未变路径 Mean/Softmax 等同样出现），输出比较全部通过，
  不影响 ReduceProd 数值结论。
- **LOW（覆盖声明）**：本任务是主机 lowering/数值复核，通过不代表真机 NPU 执行；未新增 ELF/guard 规则，未改冻结 plan，
  无设备验证。真机/ELF 需后续独立步骤与 guard 审核。
- **误差约定**：f32 乘积累加为 pairwise 结合，结果转 f16 RNE；与 numpy 顺序乘积会有舍入级差异（上表最大 8.7e-4
  绝对值 / 5.7e-4 相对，测试阈值 2e-2），属 f16 约定内。
