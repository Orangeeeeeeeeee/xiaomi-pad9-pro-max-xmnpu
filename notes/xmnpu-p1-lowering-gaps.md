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
| `tools/mlvenv/bin/python tools/test_xmnpu_p1_lowering_extra.py` | 65 passed, 0 failed（2026-12-23 22:44 终版复跑） |
| `tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py` | 52 passed, 0 failed；compile+interpret 5/5：mlp_tabular, attn_pool, wide_deep_rec, seq_tagging_mlp, embedding_lookup（矩阵 `models/reports/p4_noncnn_matrix.json`；均仅主机 compile+interpret，未真机） |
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
| embedding_lookup | supported | ok | PASS | 5.44e-05 | 0.0 |

`seq_tagging_mlp` 真实 compile+interpret 通过；max_abs=2.49e-04、max_ulp=16.0（由
harness 按整体输出统计，接近零的元素使 ULP 指标放大；绝对误差在 `run_local` 的
f16 容差内）。`wide_deep_rec` 同为既有通过项（max_ulp=119 系近零放大），非本次改动引入。
精度口径仍为 P1 的 f16 计算（Gemm 累加顺序见 lowering 原实现），未新增更高精度路径。
（`embedding_lookup` 行已按 §5 的 gather-i64 修复更新；修复前为
dry-run `unsupported` / compile `lowering_unsupported` / interpret `SKIP`。）

## 4. 遗留限制与方案

1. **embedding_lookup 运行时 int64 indices（2026-12-23 已由 §5 解除；以下保留当时记录）**：stock gather 读 int32 索引，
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

## 5. Gather 运行时 int64 索引转换（P2 gather-i64，2026-12-23 追加）

### 5.1 问题

`embedding_lookup`（`models/prepared/embedding_lookup.onnx`：输入 `token_ids` int64
`[1,8]` + 表 `embedding_table` f32 `[64,8]`，`Gather(axis=0)` → `embeddings` `[1,8,8]`）
的索引是运行时 int64 图输入。stock `gather` 节点只读 int32 索引（`in=[data, idx]`
契约），P1 lowering 无 int64→int32 转换节点，此前在 lowering 阶段报
`E_LOWERING: Gather ... runtime int64 indices ... no i64->i32 conversion kernel`，
模型无法 compile。

### 5.2 设计

不新增 ISA/内核/ELF、不触设备，复用已验证节点：

- **索引转换**：复用 stock `copy2d` 的已验证 u8 tile 内核（`demo_add_u8_copy.elf`），
  以字节元素几何把 K 个 8 字节小端 int64 的低 4 字节紧密打包为 K 个 int32：
  `copy2d(in=[I], out=conv, dtype="u8", rows=K, copy=4, src_row=8, dst_row=4,
  src_off=0, dst_off=0)`。对 `0 <= idx < 2^31` 精确得到 int32 值。
- **接入 gather**：按既有运行时索引契约发出
  `gather(in=[data, conv], out=..., dtype=..., dims=[D, inner], axis=0, K=K)`；
  `conv` 是 lowering 内部 int32 缓冲，不是图输入/输出。`token_ids` 的 io 契约仍为
  int64、logical/physical `[1,8]`、payload 64 字节（不降级、不改模型、不改索引 dtype）。
- **边界语义**：负索引/≥D 的索引其低 32 位经转换后仍为负或 ≥D，由 `GC.interpret`
  显式拒绝：`E_INTERPRET: local interpret failed: SystemExit: gather 'v_Y':
  index out of range (D=8, idx=[0, -1])`；不 clamp、不取模、不越界读表。
  常量索引与运行时 int32 索引路径行为不变（常量仍归一化负索引后做界检查）。

### 5.3 实现（`tools/xmnpu_lowering.py`）

- `LOWERING_OPS["Gather"]` strategy 文案更新；`stats` 新增
  `i64_idx_convert_nodes`。
- `_lower_gather` 运行时索引分支：允许 `i32`/`i64`（其它 dtype 仍 E_LOWERING），
  仍要求索引是 raw graph input（计算得到的索引仍报 E_LOWERING）。
  - `i32`：原路径 `in=[data, idx]`。
  - `i64`：发出上述 `copy2d`，`stats["i64_idx_convert_nodes"] += 1`，
    `in=[data, conv]`；note 记录
    `(runtime int64 input -> low-word int32 copy2d)`。
- 未改 `tools/xmnpu_onnx_importer.py`：已确认 importer 原样保留 Gather 的运行时
  int64 索引输入（`_op_Gather` 返回 `inputs=[data, idx]`、attrs axis、输出
  `dshape[:ax]+ishape+dshape[ax+1:]`，允许 int32/int64），无需修改。
- 未改 `tools/xmnpu_compile.py`、`xmnpu_onnx_int8.py`、`xmnpu_int8_ops.py`、
  `xmnpu_guard.py`、`xmnpu_graph_compiler.py`（stock 契约不变）。

### 5.4 验证

**真实模型 `embedding_lookup`（f16, lowering=p1）**
- compile status=ok；`legacy_ops=['copy2d','gather']`；
  `stats`: `i64_idx_convert_nodes=1`、`gather_nodes=1`、`int_inputs=1`、
  `copy2d_nodes=0`（转换节点单独计数）。
- lowering note：`Gather 'gather_embedding' lowered on axis 0:
  data=embedding_table D=64 inner=16 K=8 (runtime int64 input -> low-word int32 copy2d)`。
- `E.run_local`：`ran=True, ok=True, fail_count=0, max_abs=5.4389238357543945e-05,
  max_ulp=0.0`（对 ORT f32 golden，f16 容差 atol=rtol=0.02）。
- 独立参考（`np.take(embedding_table.astype(f16), token_ids, axis=0)`）与 ORT f32
  golden 转 f16 **0 mismatch**；GC.interpret 输出
  `sha256=231f16cc8f2a4b6e0486353dd2e847d7ded6a96f8051d54648ef554ad736e5a5`
  （logical f16 128B），`GC.fnv64=8afa1d1b3fb0e7e9`；输出 layout
  physical `[1,8,16]`、payload_bytes 256、64 finite；输入 `token_ids` 打包 payload
  64B、`sha256=4b636acf954fda62aff4d2ae7b6be8b1c73c4657335789928eb211551ca50d8f`。

**新增/更新测试（`tools/test_xmnpu_p1_lowering_extra.py`，断言 33→65）**
- `test_gather_runtime_int64_indices`：f32 表 `[6,4]` + 运行时 int64 索引 `[2,3]`
  compile+interpret，`max_abs=0`，输出 sha256 与 f16 `np.take` 参考一致；int64
  索引契约 linear `[2,3]`/48B、payload 精确小端 int64 bytes；legacy IR 中
  `copy2d` 为 `dtype=u8, rows=6, copy=4, src_row=8, dst_row=4, src_off=dst_off=0`，
  `gather.in[1] == conv.out`、`K=6`；负索引 `-1` 与索引 `==D(6)` 在主机侧
  契约/编码路径触发 `E_INPUT_INDEX_RANGE`（见 §5.7）。
- `test_gather_runtime_int64_embedding_model`：真实 `embedding_lookup` compile、
  `legacy_ops`/stats、interpret、int64 token_ids 契约、f16 参考 0 mismatch、
  输出 sha256/layout。
- `test_gather_gap_diagnostics`：移除旧的“runtime int64 报 E_LOWERING”断言（已不成立），
  保留 axis=1、K=65 的 E_LOWERING 诊断测试。
  `tools/test_xmnpu_noncnn.py`：`EXPECTED_PASS` 加入 `embedding_lookup`，缺口断言
  改为“copy2d+gather compile+interpret 通过”。
- `test_gather_runtime_int64_run_case_precheck`：`run_case` 在 compile 前对
  `2^32+1`、`2^40`、`==D(64)`、`-1` 四组坏 token 触发 `E_INPUT_INDEX_RANGE`，
  `work_dir` 无 `plan.xkg`/`ir_v2.json`，compile/local/device 均未运行；合法
  `[0,D)` 预检通过。

### 5.5 回归结果

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_p1_lowering_extra.py` | 65 passed, 0 failed |
| `tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py` | 52 passed, 0 failed；compile+interpret 全 5 模型通过（embedding_lookup max_abs=5.44e-05, max_ulp=0.0） |
| `tools/mlvenv/bin/python tools/test_xmnpu_onnx_gather.py --local-only` | 12/12 OK |
| `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py` | 99 passed, 0 failed |
| `tools/mlvenv/bin/python tools/test_xmnpu_ir.py` | 34/34 passed |
| `tools/mlvenv/bin/python tools/test_xmnpu_compile.py` | 28 passed, 0 failed |
| `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` | 184 tests OK |
| `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` | 65 tests OK |
| `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS |

结论：`embedding_lookup` 离线 compile+interpret 阻塞已真正解除（真实 int64 模型不降级）。
未触设备、未 commit。

### 5.6 限制与后续

1. **高 32 位截断（已由主机侧校验收口，见 §5.7）**：转换取每个 int64 的低 4
   小端字节。索引在 `[0, D)` 且高 32 位为 0 时精确；主机侧契约/编码路径现对
   高 32 位非零（如 `2^32+1`）报 `E_INPUT_INDEX_RANGE`，不再静默截断。绕过
   主机契约直接写输入字节的外部路径仍需运行时校验内核（本次未新增，见 §5.7
   覆盖边界）。
2. 运行时 int64 转换仅用于 `Gather(axis=0)`、数据表 f32/f16/i8/u8、`K<=64`
   （与 stock gather 契约一致）；axis!=0、K>64、其它 dtype 仍为 §4 显式 E_LOWERING。
3. 转换指令须在真机执行时保持索引 `[0, D)` 且高 32 位为 0；当前仅本地
   compile+interpret 验证，未做真机验证（设备任务禁区）。

### 5.7 主机侧运行时 int64 索引范围校验（2026-12-23 追加）

#### 问题

§5.6 的“高 32 位非零（如 `2^32+1`）静默按低字处理”违反“不得静默截断超范围值”
硬口径。`GC.interpret` 只能看到转换后的 int32 索引，已丢失高位信息；必须在
主机侧（契约/编码路径）用原始 int64 值做范围校验，同时不改变 input 的
dtype/shape/packing bytes 与 legacy IR 行为。

#### 设计与实现

- **lowering 元数据**（`tools/xmnpu_lowering.py`）：`Lowering.__init__` 新增
  `self.index_constraints`；`_lower_gather` 的运行时 int64 索引分支追加
  `{name, kind: "gather_index_i64", axis, D, K, gather}`；`Lowering._finish`
  按输入名挂到 `io_layout["inputs"][name]["index_constraints"]`
  （`[{"kind","axis","D","K","gather"}]`，无该约束的输入不写此键）。
  只增加元数据，plan/IR/packing 字节不变。
- **主机校验**（`tools/xmnpu_e2e_model.py`）：
  `_canon_index_constraints` 规范化/校验字段；`_validate_input_index_constraints`
  对数组逐元素拒绝 `v < 0`（运行时负索引不归一化）、`v > 0xFFFFFFFF`
  （高 32 位非零，禁止静默截断）、`v >= D`（越界），抛受控
  `E_INPUT_INDEX_RANGE`，消息含 input 名、坐标、flat 索引、值、`axis`、`D`，
  `details={input, position, flat_index, value, axis, D, kind, reason}`。
  示例消息：
  `input 'token_ids' index at (0, 2) (flat 2) = 4294967301 is invalid for runtime int64 Gather(axis=0, D=64): high 32 bits nonzero (value does not fit the int32 low-word gather index; silent truncation is not allowed)`。
  `build_io_contract` 对每个 golden 输入调用；`encode_input` 在打包前调用
  （拒绝时不产出 payload）。合法 `0 <= v < D` 且 `v < 2^32` 原样通过。
- **compile 前检查，不写 plan**（`tools/xmnpu_e2e_model.py`）：
  `_precheck_golden_index_constraints(case, golden_inputs, precision, tile_backend)`
  仅当模型含“int64 图输入作为 Gather 索引”的节点时，在内存中
  `import_onnx` + `lower_graph` 取 `io_layout` 约束并校验 golden（import/lowering
  失败留给正常编译诊断）；`run_case` 在加载 golden 后、`compile_model` 前调用。
  `compile_model` 本身是值盲的（只收模型路径，不收 golden），若直接调用会先把
  `plan.xkg`/`ir_v2.json` 写进 `out_dir`，因此 e2e 路径把校验前移。
  失败时 blocker=`E_INPUT_INDEX_RANGE`，
  `checks.io_contract.phase="precompile_index_validation"`，直接
  `status="fail"` 返回；`work_dir` 不出现 plan/IR，compile/local/device 均不运行。

#### 验证（本轮）

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_p1_lowering_extra.py` | 65 passed, 0 failed（新增 `test_gather_runtime_int64_run_case_precheck`：high32=`2^32+1`、high40=`2^40`、oob=`D=64`、neg=`-1` 四组 `run_case` 预检均先报 `E_INPUT_INDEX_RANGE`，无 `plan.xkg`/`ir_v2.json`，无 compile/local/device 运行；合法 `[0,D)` 预检通过） |
| `tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py` | 52 passed, 0 failed |
| `tools/mlvenv/bin/python tools/test_xmnpu_onnx_gather.py --local-only` | 12/12 OK |
| `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py` | 99 passed, 0 failed |
| `tools/mlvenv/bin/python tools/test_xmnpu_ir.py` | 34/34 passed |
| `tools/mlvenv/bin/python tools/test_xmnpu_compile.py` | 28 passed, 0 failed |
| `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` | 184 tests OK |
| `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` | 65 tests OK |
| `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS |

#### 覆盖边界

- **已覆盖**：xmnpu 主机端工具链的输入路径——`encode_input`（打包前）、
  `build_io_contract`（golden 契约）、`run_local`（经 contract 编码）、
  `run_case`（local/dry_run e2e，经 `_precheck_golden_index_constraints`
  在 compile 前校验）。校验对象是 golden/调用方传入的原始 int64 值，
  须 `0 <= v < D` 且 `v < 2^32`。
- **未覆盖（外部路径）**：绕过上述主机契约、直接把原始字节写入输入 buffer 的
  路径（如 device runner 的 hex/bin 输入、外部直接修改 legacy IR 输入、其他
  工具）。这些路径没有运行时 int64 索引校验内核/ISA；本次不新增未验证 ELF、
  不触设备。若需覆盖，需新增运行时校验节点/内核（或在 runner 入口做等价的
  64-bit 范围检查）+ 真机验证。
- 直接调用 `xmnpu_compile.compile_model` 是值盲的（不接收 golden 输入值），
  无法在 compile 内校验索引值；调用方应先经 `encode_input`/
  `build_io_contract`（或走 `run_case`）。范围约束仍为 `Gather(axis=0)`、
  `K<=64`、表 dtype f32/f16/i8/u8；运行时索引须为 int32/int64 图输入（计算
  indices 仍是 `E_LOWERING`）。约束值上限同时受 `D` 与 `2^32-1` 限制，
  即 `0 <= v < min(D, 2^32)`。真机验证未做（设备任务禁区）。
