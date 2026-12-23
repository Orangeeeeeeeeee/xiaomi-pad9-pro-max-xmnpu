# P1 lowering 缺口补齐：rank-3 NLC 图输入与 Gather(axis=0)

日期：2026-12-23；负责：kc-lower；范围：P4 新增非 CNN 模型
`seq_tagging_mlp`（输入 f32 [1,16,8] NLC，Flatten(axis=1)→Gemm→Relu→Gemm→Reshape）
与 `embedding_lookup`（int64 [1,8] 输入 + Gather(axis=0) f32 表 [64,8]）。
统一使用 `tools/mlvenv/bin/python`；未触碰设备/adb，未提交。

## 1. 修改内容

### tools/xmnpu_lowering.py
- `_init_state`（约 327-430 行）：
  - 接受 rank-3 图输入 `[N,S,C]`（NLC 线性）；物理 buffer `[N,L,Cp]`，`Cp=_align(C)`
    （PAD_ALIGN=16），字节数 `N*L*Cp*2`，record `{"rank":3, "N","L","C","Cp"}`，
    `stats["rank3_inputs"]`。原 rank-4/rank-2 行为不变。
  - 接受 i32/i64 原始整数索引输入（不填充，按元素字节数暂存，供 Gather 运行时索引）。
  - 接受 i8/u8 原始整数表输入/常量（rank 2/3/4；最内维 padding 到 `Cp=_align(C)` 字节，
    不经 f16 转换；`stats["int_table_inputs"]`）。其它 dtype 仍 E_LOWERING。
- `_io_entry`（约 3512 行起）：rank-3 线性 entry 输出 logical `[N,L,C]` /
  physical `[N,L,Cp]`；新增 i8/u8 原始整数 buffer entry（dtype `int8`/`uint8`，
  physical `logical[:-1]+[Cp]`，channel_pad=Cp）；i32/i64 保持不填充。
- `_canon_ready`：允许 rank-3 目标（源 rank-3 `N*L` 匹配或 rank-2 行匹配，保留
  Cp）；拒绝整数 buffer 被当 float 重表达。
- `_ensure_ready`：常量 rank-3 物化为 `[N*L, Cp]` f16；整数表不在该路径物化。
- `_lower_reshape`：新增
  - `[N,L,C]`→`[N,L*C]`：Cp3==C3 且 Cp2==K2 时零拷贝同 buffer，否则 copy2d 重排
    （逐 batch，行数上限 65535）。
  - `[M,Ctot]`→`[N,L,C]`：copy2d 重排（逐 batch；源行连续条件或 N==1）。
- `_lower_gather`（新增，约 3233 行）：Gather(axis=0)，通过 stock `gather` 节点：
  - `dims=[D, inner]`（物理行数 D、行内物理元素数 inner；`_gather_shape` 解析），
    `K` 为索引元素总数；K 上限 `_POOL_GATHER_K_MAX=64`，超限 E_LOWERING。
  - 常量整型 indices（任意 int 类型）走 `idx_hex`（int32 LE K 个），负数按 ONNX
    语义 `+D`，越界/数量不符 E_SHAPE_INFER；indices 必须常量或 i32 图输入。
  - 非常量 int32 图输入走 `in=[data, idx]`；非常量 int64 明确 E_LOWERING（见 §4）。
  - 数据表 dtype f32/f16 → 表物化为 f16（f32 先转 f16），输出 f16；i8/u8 → 原始
    整数表（常量或图输入），gather 节点 `dtype=i8/u8`，输出 int8/uint8，io entry
    报精确整数 dtype。整数输出仅允许作为图输出且不被其它节点消费，否则 E_LOWERING。
  - 输出形状支持：rank-2 `[K,C]`、rank-3 `[K0,K1,C]`、rank-3 `[K,L,C]`（数据 rank-3）；
    其他由 indices/data rank 组合产生的输出 rank 报 E_LOWERING。
- `LOWERING_OPS` 增加 `Gather` 条目并更新 dunder hint 文案。

### tools/xmnpu_onnx_importer.py
无需修改：`_op_Gather` 已保留 `axis`、按 data dtype 推导输出（f32/f16/i8/u8），
支持常数折叠（np.take）与 indices 为 int32/int64 输入。验证手段为
`test_xmnpu_p1_lowering_extra.py` 的常量/运行时 int32/i8/f16 用例与 `test_xmnpu_ir.py`。

### tools/test_xmnpu_noncnn.py
- `EXPECTED_PASS` 增加 `seq_tagging_mlp`（真实 compile+interpret 通过）。
- 增加 `embedding_lookup` 断言：当前真实状态为 `lowering_unsupported`，错误信息含
  `int64`（E_LOWERING 诊断，非崩溃）。
- 原 3 个通过模型与 ≥3 断言不变，未把未支持写成支持。

### tools/test_xmnpu_p1_lowering_extra.py（新增）
33 条断言：rank-3 IO 的 io_layout/物理字节/逐位 pack_input(零 padding)/unpack_output
与 identity compile+interpret 逐位；Gather 常量 int64 索引（含 -1、idx_hex）；
Gather 运行时 int32 索引（in=[data, idx]，int32 输入无 padding 精确 24B payload）；
embedding_lookup 等价退化图（f32 表 [64,8] + 常量 int64 索引 [1,8] → [1,8,8]，idx_hex）；
i8 常量表（输出 int8 契约物理 `[1,2,Cp]`）与 i8 运行时表（输入契约 `int8`、
physical `[8,Cp]`、逐位 pack、结果 max_abs=0）；f16 运行时表；
E_LOWERING 诊断：运行时 int64 索引、axis=1、K=65。

## 2. 测试命令与结果

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_p1_lowering_extra.py` | 33 passed, 0 failed |
| `tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py` | 53 passed, 0 failed；compile+interpret：mlp_tabular, attn_pool, wide_deep_rec, seq_tagging_mlp |
| `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py` | 99 passed, 0 failed |
| `tools/mlvenv/bin/python tools/test_xmnpu_ir.py` | 34/34 passed |
| `tools/mlvenv/bin/python tools/test_xmnpu_compile.py` | 28 passed, 0 failed |
| `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` | 184 tests OK |
| `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` | 65 tests OK |
| `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS |

## 3. 非 CNN 模型 comparison（models/reports/p4_noncnn_matrix.json）

| model | dry-run | compile-p1 | interpret | max_abs | max_ulp |
|---|---|---|---|---|---|
| mlp_tabular | supported | ok | PASS | 3.48e-05 | 1.0 |
| attn_pool | supported | ok | PASS | 3.41e-04 | 1.0 |
| wide_deep_rec | supported | ok | PASS | 7.50e-04 | 119.0 |
| seq_tagging_mlp | supported | ok | PASS | 2.49e-04 | 16.0 |
| embedding_lookup | unsupported | lowering_unsupported | SKIP | - | - |

`seq_tagging_mlp` 真实 compile+interpret 通过；max_abs=2.49e-04、max_ulp=16.0（由
harness 按整体输出统计，接近零的元素使 ULP 指标放大；绝对误差在 `run_local` 的
f16 容差内）。`wide_deep_rec` 同为既有通过项（max_ulp=119 系近零放大），非本次改动引入。
精度口径仍为 P1 的 f16 计算（Gemm 累加顺序见 lowering 原实现），未新增更高精度路径。

## 4. 遗留限制与方案

1. **embedding_lookup 运行时 int64 indices（阻塞点）**：stock gather 读 int32 索引，
   P1 lowering 没有 int64→int32 转换节点（Cast 不在 P1 lowering 算子表；
   `xmnpu_int8_ops`/`xmnpu_onnx_int8` 的量化路由不覆盖此路径）。当前给出
   `E_LOWERING: Gather ... runtime int64 indices ... stock gather kernel reads int32 ...`
   明确诊断。可行方案：
   - 导出侧：把 gather indices Cast 到 int32，或作为 initializer（此时走 idx_hex，
     已有测试覆盖）；
   - 编译侧后续：为 i64 图输入在 lowering 增加一个 i64→i32 截取（读低 4 字节 /
     下采样 copy）或引入 int32 索引落盘转换内核，随后即可复用现有 `in=[data, idx]`。
2. **Gather 仅 axis=0**：axis!=0 报 E_LOWERING（需 transpose/reshape 或在 lowering
   增加按轴 gather 分解）；**K>64** 报 E_LOWERING（stock gather block=[32,K,1] 限制，
   可拆成多段 K<=64 的 gather 后合并，尚未实现）。
3. **Gather 数据表**：rank 2/3/4、dtype f32/f16/i8/u8；scalar 索引、非表来源或
   其它 dtype 报 E_LOWERING。i8/u8 输出仅支持作为图输出（无整数消费者路径，
   Cast/Dequantize 等未实现）；整数常量/输入表按最内维 padding 到 16 字节。
   运行时 i8/u8 表输入和常量表均已测试。
4. **f32 表计算为 f16**：P1 遵循内部 f16 计算口径，f32 表结果按 f16 精度（输出
   contract 为 f16）；若需 f32 累加/输出需另立路由（未做）。
5. **rank-3 图输入/输出**：仅线性 NLC，物理 `[N,L,Cp]`（Cp=align16）；NLC 重排
   （Flatten/Reshape）走 copy2d，行数 >65535 报 E_LOWERING；未支持 rank-3 直接
   NHWC 以外的语义。rank-3 输入被 Conv 等 rank-4 算子消费时由现有算子形状检查报错
   （本次目标模型是 Flatten→Gemm，已覆盖）。
6. **未改文件与协同**：未修改 `tools/xmnpu_compile.py`、`tools/xmnpu_onnx_int8.py`、
   `tools/xmnpu_int8_ops.py`、`tools/xmnpu_guard.py`、`tools/xmnpu_graph_compiler.py`
   （kc-ir 并发区）；未做真机验证（设备任务为禁区），结论为本地 compile+interpret。
