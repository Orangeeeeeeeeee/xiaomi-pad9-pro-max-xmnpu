# P2 循环 IR v1（`tile_loop` / `tma_loop_v1`）接口与校验

> Owner：kc-ir（task-90）；首版 2026-12-22 11:16，契约对齐 kc-asm P-L2a 后 11:30，
> 按实际实现校准 11:43。状态：**LOCAL-ONLY**，未触设备；`tma_loop_v1` 在 P-L2a 真机 PASS +
> guard 登记前 fail-closed（`TMA_LOOP_V1_DEVICE_VERIFIED=False`、`TMA_LOOP_V1_GUARD_REGISTERED=False`）。
> 写范围：本文件、`tools/xmnpu_tileir_loop.py`、`tools/test_xmnpu_tileir_loop.py`、
> `notes/xmnpu-p2-tileir-interface.md`（追加 §10）；未改 GC / TileIR / guard / compile。

## 1. 交付物

- `tools/xmnpu_tileir_loop.py`（1530 行）：`xmnpu-tileir-loop-v1` 规范，负责 parse / normalize /
  validate / canonicalize / kernel key / ELF 名 / plan_args / guard_contract / 生成门闩；
  **纯函数，无 ELF 生成、无设备、无 GC 依赖**；仅 import `xmnpu_tileir`（表达式/几何校验）。
- `tools/test_xmnpu_tileir_loop.py`（约 1020 行，15 checks，离线）：
  `tools/mlvenv/bin/python tools/test_xmnpu_tileir_loop.py` → **15/15 PASS**（11:36 复跑）。
- 本笔记：schema 冻结、实际校验规则、API、guard 契约、与 kc-asm `tools/xmnpu_p2_tmaloop.py`
  和 kc-elem `notes/xmnpu-p2-loopgen-design.md` 的字段对齐与评审结论。

## 2. 建模边界与 wire/canonical schema

- 当前唯一模板：`tma_loop_v1`（2 个 TMA 描述符 A@0 / C@2 + u64 count@slot4）。
  `alu_loop_v1`（kc-elem 档 A）尚未在本模块建模；`template="alu_loop_v1"` → `E_LOOP_TEMPLATE`
  （待与 kc-elem 对齐后作为独立模板扩展，不混入 `tma_loop_v1`）。
- 2 描述符 ABI 是硬约束：输入若带 `abi`（字符串或 `{"name","desc_slots"}`）/顶层 `desc_slots`，
  只接受 `name="tma_loop_v1_2desc"`、`{"a":0,"c":2}`；带 `b` 或 C=4/6 → `E_LOOP_ABI_DESC`/
  `E_LOOP_ABI_SLOT`（`C@slot6`、3 描述符候选未验证，须另立 ABI+新探针）。
- 规范化后 `LoopProgram.data` 顶层键：
  `schema, template, name, tiling, compute, desc_slots, params, loop, advance, body, sync,
  predication, sink, notes`（`abi` 是输入/构造视图 `program.abi`，canonical 存 `desc_slots`）。

### 2.1 `tiling`

| 字段 | 规则 |
|---|---|
| `rows_per_block` | 默认 1，范围 1..65535（P-L2a 仅 rows=1；仅元数据，不进 kernel key） |
| `width` | 必填，1..65535（逻辑行宽，元素） |
| `box_width` | 必填（别名 `tiling.box`），1..min(width,512) |
| `row_stride_bytes` | 必填，须被 in_elem 和 out_elem 整除；`width ≤ stride_bytes/elem ≤ 65535`（in 与 out 两个方向）；`width*max(elem) ≤ stride` 隐含 |
| `in_dtype`/`out_dtype` | 构成（f32/f16/u8/i8）；可用 `in_elem`/`out_elem` 推导（4→f32、2→f16、1 因 u8/i8 歧义必须显式 dtype）；dtype 与 elem 冲突 E_LOOP_TILING_ELEM |

- 错误：缺/多字段 `E_LOOP_TILING_FIELD`；box 超出 `E_LOOP_TILING_BOX`；stride 不整除/过小/过宽
  `E_LOOP_TILING_STRIDE`；dtype 非法 `E_LOOP_DTYPE`；elem 非法 `E_LOOP_TILING_ELEM`。
- P-L2a 实测探针上限由 guard contract `probe_bounds_p_l2a` 给出（width=512、box=512、
  row_stride_bytes≤8192、4B 对齐、count 1..4）；schema 本身允许通用 box≤512/width≤65535/stride≤65535 elems，
  **生成后端/guard 必须再按 P-L2a 探针界限收紧**。另 `tiling_contract.row_stride_bytes_alignment`
  要求行别名基址 `r*row_stride_bytes` 16B 对齐（kc-elem row_fallback E_ROW_ALIGN 先例；schema 未强制，
  后端/guard 检查）。

### 2.2 `compute` 与 ALU 表达式

- `compute` 输入可 `auto/f32/f16/int`（缺省 auto）；规范化为 `f32/f16/int`（`T.v1_config(fn)["comp"]`）。
- body 内恰有一个 `alu`，表达式为单个 TileIR v1 表达式树，经 `T.pointwise("loop_alu", out_dtype,
  box_width, expr, width=box_width, in_dtype=..., out_dtype=..., compute=..., params=sorted(used),
  rows=1, stride_a=s_in, stride_c=s_out)` 校验；失败 `E_LOOP_EXPR`。
- 表达式节点白名单：`const{op,value}`、`load{op,tensor}`、`param{op,slot}`、`relu{op,a}`、`neg{op,a}`、
  `abs{op,a}`、`clamp{op,a,lo,hi}` 及 `T.ALU_OPS` 的 `{op,a,b}`；任何未知/多余字段 `E_LOOP_EXPR`。
- `load` 只允许 `tensor="a"`（`tensor="b"` → `E_LOOP_EXPR_TENSOR`）；**`rowparam` 明确拒绝**
  （`E_LOOP_EXPR_ROWPARAM`；P-L2a 仅标量 params 6/7）。表达式必须至少 load 一次 a
  （常量/仅 param 的 body → `E_LOOP_EXPR_NO_INPUT`）。
- `param.slot` 只允许 6/7（`E_LOOP_EXPR_PARAM`）。`params` 仅允许键 `"6"`/`"7"`（或顶层别名 `p6`/`p7`），
  值为有限数；定义未用或引用未定义均报错（`E_LOOP_PARAM_UNUSED` / `E_LOOP_PARAM_MISSING`）；
  多余 slot `E_LOOP_PARAM_FIELD`。

### 2.3 `loop` 与 count

- canonical：`{"var": ident, "kind":"counted", "count": C, "start":0, "step":1, "unroll":1, "depth":0}`。
- `var` 必须标识符（`E_LOOP_LOOP_FIELD`）；`kind` 仅 counted；start=0、step=1、unroll=1、depth=0
  （单循环、无嵌套/展开/非 1 步长）；输入 `loop.slot` 为可选别名：必须为 4（`E_LOOP_COUNT_SLOT`），
  规范数据不保留该字段。
- `count` 输入可以是整数（当 compile_time）或对象：
  - `{"kind":"compile_time","value":N}`，N∈1..0x7FFFFFFF；别名 kind `const`/`const_int`；
  - `{"kind":"argv_u64","slot":4}`，slot 固定 4（别名 kind `arg_u64_slot`/`arg_u64`/`u64`/`u64_argv4`）；
    默认 slot=4，slot≠4 → `E_LOOP_COUNT_SLOT`（slot8 已证 StreamSync=14；count 占 word 4/5）。
  - 其他 kind/非对象/非整数 → `E_LOOP_COUNT_KIND`；值 0/负/越界 → `E_LOOP_COUNT_VALUE`；
    count slot 与描述符 slot 冲突也报 `E_LOOP_COUNT_SLOT`。

### 2.4 `advance` 与 `body`

- `advance` 必填、非空列表，每项 `{var, delta_bytes, per_iter}`：
  - `var` 标识符、列表内唯一（`E_LOOP_ADVANCE_VAR`/`E_LOOP_ADVANCE_DUP`）；
  - `delta_bytes` 1..0x7FFFFFFF 整数（`E_LOOP_ADVANCE_FIELD`）；缺省/必须 `per_iter=true`
    （false → `E_LOOP_ADVANCE_PER_ITER`）；schema **不做** delta 字节对齐检查（hint 提示按行字节对齐；
    后端/guard 校验）；
  - 每个 advance var 必须被至少一个 tma_load/tma_store 引用（`E_LOOP_ADVANCE_UNUSED`），
    引用未声明 var → `E_LOOP_ADVANCE_REF`。
- `body` 固定形状：`[tma_load(a, advance=var), alu(expr), tma_store(c, advance=var), advance(ref)...]`；
  advance 操作顺序必须与 advance 声明顺序一致（`E_LOOP_ADVANCE_ORDER`）；缺/多/乱序/未知 op/多余字段
  → `E_LOOP_BODY_ORDER`/`E_LOOP_BODY_OP`/`E_LOOP_BODY_FIELD`。`tma_load` 必须 desc=`a`、`tma_store`
  必须 desc=`c`，否则 `E_LOOP_ABI_DESC`。body 是语义四步（P-L2a 实际 wait/sync 由 sync 表达）。

### 2.5 `sync`

- 缺省：`{"prologue":[], "per_iter":["load_wait","sync"], "epilogue":["sync7_sync3"]}`。
- `prologue` 仅 `[]`（`["sync"]` 等 → `E_LOOP_SYNC`；P-L2a 探针无 prologue sync）。
- `per_iter` 必须恰为 `["load_wait","sync"]`（对应 d60/01 b5l=4 与 b5l=1）；含 sync7/sync3/sync7_sync3/
  sync4 等 → `E_LOOP_SYNC_UNVERIFIED`（循环内 sync 未验证，逐版 fail-closed）；其他缺失/顺序/重复 →
  `E_LOOP_SYNC`；非字符串 → `E_LOOP_SYNC_TOKEN`；未知 token → `E_LOOP_SYNC_TOKEN`。
- `epilogue` 只接受 `["sync7_sync3"]`（输入 `["sync7","sync3"]` 会被归一为前者；
  对应 SYNC7(1,0,0,7)+SYNC3(2,0,0,3)）；其他 `E_LOOP_SYNC`。
- 多余 sync 字段 → `E_LOOP_SYNC`。`sync7`/`sync3` token 本身在 `SYNC_TOKENS` 白名单内仅供错误诊断/
  归一识别，不可放入 per_iter。

### 2.6 `predication` 与 `sink`

- `predication` 缺省 `{"mode":"none"}`；输入字符串 `"none"`/`"external_nodes"` 可转对象。
  - `none`、`external_nodes`：可用、无需 pending；
  - `tail_box`：需 `allow_pending=True`，且 count 必须 `compile_time`（否则 `E_LOOP_PRED_COUNT`）、
    `tail_box_width` 必填且 1≤W<box_width（缺/越界/等于 box → `E_LOOP_PRED_TAIL`）、
    `iteration` 仅 `"last"`（其他 → `E_LOOP_PRED_TAIL`）；进入 pending，始终被 generation 门闩阻断；
    无 allow_pending 直接 `E_LOOP_PENDING`；
  - `mask` 一律 `E_LOOP_PRED_UNSUPPORTED`（保留、拒绝）；未知 mode/字段 → `E_LOOP_PRED`。
- `sink` canonical 为字符串：`"epilogue"`（缺省；允许）或 `"per_iter"`（无 `allow_pending` →
  `E_LOOP_PENDING`；pending 后仍阻断生成）；其他值 → `E_LOOP_SINK`。**不存在** sink 对象/ops 列表。

### 2.7 别名与 canonical 化

- 输入别名：`guard_template`→`template`（与 template 同给须一致，否则 `E_LOOP_TEMPLATE`）；
  `tiling.box`→`box_width`；`tiling.in_elem/out_elem` 推导 dtype；
  count 整数/`const`/`const_int`/`arg_u64_slot`/`arg_u64`/`u64`/`u64_argv4`→canonical
  `compile_time`/`argv_u64`；`loop.slot=4` 别名；顶层 `p6`/`p7`→`params`；
  `sync.epilogue=["sync7","sync3"]`→`["sync7_sync3"]`；`predication` 字符串→对象。
- 不存在 `tail_policy` 别名、不存在 `rowparam`、不存在 sink 对象形式；顶层未知键 → `E_LOOP_SCHEMA`。

### 2.8 诊断错误码

`E_LOOP_SCHEMA/TEMPLATE/NAME/NOTES/TILING_FIELD/TILING_BOX/TILING_STRIDE/TILING_ELEM/DTYPE/COMPUTE/
ABI/ABI_DESC/ABI_SLOT/LOOP_FIELD/COUNT_KIND/COUNT_SLOT/COUNT_VALUE/ADVANCE_MISSING/ADVANCE_FIELD/
ADVANCE_PER_ITER/ADVANCE_VAR/ADVANCE_DUP/ADVANCE_REF/ADVANCE_ORDER/ADVANCE_UNUSED/BODY_FIELD/BODY_OP/
BODY_ORDER/EXPR/EXPR_TENSOR/EXPR_ROWPARAM/EXPR_PARAM/EXPR_NO_INPUT/PARAM_FIELD/PARAM_MISSING/
PARAM_UNUSED/PRED/PRED_UNSUPPORTED/PRED_TAIL/PRED_COUNT/SYNC/SYNC_UNVERIFIED/SYNC_TOKEN/SINK/
PENDING/NOT_READY`。

`LoopDiagnostic` 字段 `code/severity/path/message/hint`；`LoopIRError.diagnostics` 为诊断列表，
`.diagnostic` 为首条（兼容单错误访问）；`str(err)` 含 code/path。

## 3. kernel key / plan_args / guard_contract / 门闩

- **canonical hash**：`program.canonical_hash()` = sha256(canonical JSON 全字段)（含 name/notes/
  count 值/params 值/符号名）。`loop_canonical_json/hash` 是相应顶部函数。
- **kernel key**：`program.kernel_key()` = `loop:<template>:<sha256(kernel_dict)>`；`kernel_name` =
  `loop_<template>_<sha256[:10]>`；`elf_name` = `<kernel_name>.elf`。
  `kernel_dict` 包含：schema/template/abi(name+desc_slots)/tiling(仅 width,box_width,row_stride_bytes,
  in_dtype,out_dtype)/compute/params_slots(排序的槽号，不含值)/loop(kind,start,step,unroll,depth)/
  advance(delta_bytes,per_iter；不含 var 名)/body(load desc+advance 序号、alu expr、advance ref 序号)/
  sync/predication/sink。
  **不包含**：name、notes、count 种类与值、params 值、rows_per_block、loop var 名、advance var 名、
  buffer VA/len/arg 值。因此 count 值、params 值、name/notes、var 名变化不改变 kernel key；
  count kind（argv_u64 vs compile_time）也不改变 key（仅运行期运输方式不同）；delta/dtype/stride/
  compute/expr/predication/tail_box 变化改变 key。命名空间与 TileIR v1 `canonical_func_key()` 分开，
  不复用 stock allowlist/sha。
- **`loop_plan_args(program, *, allow_pending=False)` 实际返回键**：
  `schema, template, name, abi, abi_descriptors{a:{slot,k_arg_raw},c:{slot,k_arg_raw}}, count{kind,slot,
  k_arg_raw,value,kernel_key_includes_value:false,immediate_or_arg:"u64@slot4"}, k_arg_raw
  ["0x0300","0x0302","0x0304"], tiling{rows_per_block,width,box_width,row_stride_bytes,in_dtype,
  out_dtype,in_elem,out_elem,in_stride_elems,out_stride_elems}, advance, loop, compute, params, sync,
  predication, sink, device_verified, guard_registered, pending_features, generation_ready, blockers,
  canonical_hash, kernel_hash, kernel_key, kernel_name, elf_name`。
  **不**返回 args/buffers/traversal 等 plan 列表字段（那是 loopgen/GC 集成层的职责）；当前
  `generation_ready` 恒 false，blockers 列 P-L2a 未过、guard 未登记及 pending 特性。
- **`loop_guard_contract(program=None, *, allow_pending=False)` 实际顶层键**：
  `schema, template, abi("tma_loop_v1_2desc"), status("proposed_pending_p_l2a"), device_verified,
  guard_registered, abi_contract, tiling_contract, template_recipe, probe_bounds_p_l2a,
  predication_contract, sink_contract, loop_contract, canonical_key_contract, static_checks,
  negative_tests, sha_policy, pending_evidence`；当传入 program 时另有 `expected{name,kernel_key,
  kernel_name,elf_name,canonical_hash,kernel_hash,epoch_elf_bytes:null,blockers}`。
  关键内容：
  - `abi_contract`：`desc_slots{a:0,c:2}`、`kernel_abi{sreg:32,vreg:16,dsmem:128,control_raw:"0x2630",
    mode_raw:"0x18",info_word2:7}`、`count{kind:"u64",slot:4,k_arg_raw:"0x0304",words:[4,5]}`、
    `k_arg_raw:[0x0300,0x0302,0x0304]`、`descriptor_windows{a:"0x0000",c:"0x2000 (candidate, unverified)"}`、
    `binding:"c00/50 low=0x800+slot + c00/20 low=0x20800+slot (stock DemoAdd form)"`、`forbidden` 列表
    （count@slot8、3 描述符/C@6/C@4、复用 stock counted_loop_v1/tma_pointwise_v1/multi_tma_pass_v1/v2、
    d4c/06 当分支/屏障/终止 marker、d54、f00、d02/06、新 d00 语义等）、`candidate_unverified` 列表
    （C@slot2→window 0x2000、a00/a20 每轮 TMA 坐标经 offset vregs 推进(602/14)、epilogue SYNC7+SYNC3
    排空全部 loop stores、count>1 生成 count 个输出行）。
  - `template_recipe`：`count_instructions`（d02/13 0x6004 初始化、copyKernel prologue 后 d44/02 早退、
    d02/13 0xc004 每轮递增、d4c/02 回边而非 d4c/06）、`prologue_recipe`、`body_recipe`（a00 load A →
    d60/01 b5l=4 → ALU → d60/01 b5l=1 → a20 store C → advance A/C offset vregs（602/14 add stride_bytes；
    单一共享 advance var 同时推进两者或独立 vars）→ copyKernel 计数尾）、`sync_recipe`
    `{prologue:[[]], per_iter:["load_wait","sync"], epilogue:["sync7_sync3"]}`、`tail_recipe`
    （SYNC7+SYNC3 仅在 epilogue，后接 stock 固定段终止符 d4c/06）、`tma_note`（无新 ISA 编码）。
  - `probe_bounds_p_l2a`：width=512、box_width=512、row_stride_bytes_max=8192、align 4、count 1..4
    （local probe）；注明 schema 更宽、后端/guard 必须按实测上限收紧。
  - `predication_contract`：supported `none/external_nodes`，pending `tail_box`，rejected `mask`；
    `sink_contract`：supported `epilogue`，pending `per_iter`；`loop_contract`、`canonical_key_contract`
    （namespace/kernel_name/elf_name/includes/excludes/separate_from）、`static_checks`、`negative_tests`、
    `sha_policy`、`pending_evidence`。
- **生成门闩**：模块级布尔常量 `TMA_LOOP_V1_DEVICE_VERIFIED=False`、
  `TMA_LOOP_V1_GUARD_REGISTERED=False`；`assert_generation_ready(prog)` 在两者任一 false 或
  `prog.pending` 非空时抛 `E_LOOP_NOT_READY`（消息列出 blockers）。**任何调用方（loopgen/GC）生成 ELF
  前必须调用它**；测试只允许用 `unittest.mock.patch` 进程内临时翻转以验证门闩行为，不得落盘/生成/部署
  真机内核。P-L2a 真机 PASS + kc-guard2 登记模板/SHA 后，由 kc-ir 按 lead 证据更新常量并记录。

## 4. API（稳定；kc-elem loopgen / GC / guard 可直接 import）

```python
from xmnpu_tileir_loop import (
    SCHEMA, TEMPLATE, LoopDiagnostic, LoopIRError, LoopProgram,
    parse_loop, validate_loop, serialize_loop,
    loop_canonical_json, loop_canonical_hash, loop_kernel_canonical,
    loop_kernel_hash, loop_kernel_key, loop_kernel_name, loop_elf_name,
    assert_generation_ready, loop_plan_args, loop_guard_contract, example_loop,
)
```

- `parse_loop(data_or_program, *, allow_pending=False) -> LoopProgram`
  - `data` 可为完整 dict、JSON 字符串/bytes 或已校验 `LoopProgram`；失败抛 `LoopIRError`
    （`.diagnostics` 列表、`.diagnostic` 首条）。
  - `LoopProgram` 字段/属性：`.data`（canonical dict copy）、`.pending`（pending 特性 tuple）、
    `.template/.name/.abi/.tiling/.loop/.count/.body/.advance/.predication/.sink/.params`；
    方法 `.to_dict()/.to_json()/.canonical_json()/.canonical_hash()/.kernel_dict()/
    .kernel_canonical_json()/.kernel_hash()/.kernel_key()/.kernel_name()/.elf_name()/
    .plan_args()/.guard_contract()/.generation_blockers()/.validate()`。
- `validate_loop(data, *, allow_pending=False) -> List[LoopDiagnostic]`（不抛异常，返回诊断列表）。
- `serialize_loop(data_or_program, *, allow_pending=False) -> str`（canonical JSON，2 缩进，
  `ensure_ascii=False`？按 `_canonical_json`：sort_keys，UTF-8 原样）。
- 顶层键函数：`loop_canonical_json/hash`（全字段）；`loop_kernel_canonical/hash/key/name/elf_name`
  （kernel 视图；签名均 `(program, *, allow_pending=False)`）。
- `assert_generation_ready(program, *, allow_pending=False) -> LoopProgram`（门闩）。
- `loop_plan_args`、`loop_guard_contract` 见 §3。
- `example_loop() -> dict`：P-L2a 候选 f32 行循环示例（name=ProbeTmaLoopF32、width=512、box_width=512、
  row_stride_bytes=2048、advance row_off delta 2048、2 描述符、u64 count@4、`argv_u64`、sync
  `prologue=[]/per_iter=[load_wait,sync]/epilogue=[sync7_sync3]`、`sink="epilogue"`、
  `predication={"mode":"none"}`）。
- CLI（`argparse`）：
  - `python tools/xmnpu_tileir_loop.py --example`：打印 example 的 canonical JSON、plan_args
    （含 generation_ready=false 与 blockers）、guard_contract 摘要；
  - `--validate FILE.json`：解析并校验文件（rc 0/2，打印 canonical/hash 或诊断）；
  - `--guard-contract [--example]`：输出 guard 契约（可带 example 的 expected）。

## 5. 示例（`example_loop()` 的 canonical 形态，与 kc-asm `ProbeTmaLoopF32` 对齐）

```json
{"schema":"xmnpu-tileir-loop-v1","template":"tma_loop_v1","name":"ProbeTmaLoopF32",
 "tiling":{"rows_per_block":1,"width":512,"box_width":512,"row_stride_bytes":2048,
           "in_dtype":"f32","out_dtype":"f32"},
 "compute":"f32","desc_slots":{"a":0,"c":2},"params":{},
 "loop":{"var":"i","kind":"counted","count":{"kind":"argv_u64","slot":4},
         "start":0,"step":1,"unroll":1,"depth":0},
 "advance":[{"var":"row_off","delta_bytes":2048,"per_iter":true}],
 "body":[{"op":"tma_load","desc":"a","advance":"row_off"},
         {"op":"alu","expr":{"op":"add","a":{"op":"load","tensor":"a"},
                               "b":{"op":"const","value":1.0}}},
         {"op":"tma_store","desc":"c","advance":"row_off"},
         {"op":"advance","ref":"row_off"}],
 "sync":{"prologue":[],"per_iter":["load_wait","sync"],"epilogue":["sync7_sync3"]},
 "predication":{"mode":"none"},"sink":"epilogue","notes":"P-L2a candidate ..."}
```

`rowparam` 不在此模板的 ALU 白名单内（会被 E_LOOP_EXPR_ROWPARAM 拒绝）。`kernel_key` 例：
`loop:tma_loop_v1:07e840f5…f719`；`kernel_name`=`loop_tma_loop_v1_07e840f535`；
`elf_name`=`loop_tma_loop_v1_07e840f535.elf`；`generation_ready=false`。

## 6. 与 kc-elem `notes/xmnpu-p2-loopgen-design.md` 的评审结论（D0）

1. **命名**：同意 `tile_loop`=IR/compile-time 循环与 `LoopSpec`/loop program；模板名使用
   `tma_loop_v1`（P-L2a 候选）；`alu_loop_v1` 作为后续独立模板，不复用
   counted_loop_v1/multi_tma_pass_v1/v2。
2. **字段形状（§3）**：以本模块 canonical schema（§2）为准，请 loopgen 不要另立不兼容字段：
   - count：canonical `{"kind":"argv_u64","slot":4}` / `{"kind":"compile_time","value":N}`；
     `arg_u64_slot`、`u64_argv4` 等仅作输入别名（统一归一为 `argv_u64`）；`loop.slot=4` 仅输入别名，
     canonical 数据无 `loop.slot`；count 与描述符槽冲突拒。
   - `advance`：**必填非空列表**（不是 `"none"` 占位），每项 `{var,delta_bytes,per_iter:true}`；
     P-L2a 每轮推进 A/C 偏移 vreg（delta_bytes=2048 f32 示例），不能改成重载描述符；`alu_loop_v1`
     如需无 advance 需等其独立模板定义（不放宽本模板）。
   - `sync`：三槽 `prologue=[]`、`per_iter=["load_wait","sync"]`、`epilogue=["sync7_sync3"]`；
     kc-elem 设计中的 `sync7/sync3 only epilogue` 与 loop 内 sync 标 pending 一致；canonical 后
     `["sync7","sync3"]` 归一为 `["sync7_sync3"]`，但 per_iter 不能省；prologue 只允许 []。
   - `predication`：对象 `{mode: none|external_nodes|tail_box}`；`tail_box` 仅 compile_time count +
     allow_pending（pending），`iteration` 只 `last`；`mask` 拒绝；**没有** `tail_policy` 输入别名
     （kc-elem 设计中的 `tail_policy` 需改称 `predication`）。
   - `sink`：字符串 `"epilogue"`（per_iter 为 pending 仅 allow_pending）；**不是** `{kind:"epilogue"}`。
   - `body`：四步语义 `[tma_load a, alu, tma_store c, advance...]`；kc-elem 设计 body 中的 wait/store_wait
     节点不要放进 IR body，位置由 sync 表达（若 loopgen 需要显式节点，应在后端发射，不入 schema）。
   - `rowparam` 不在 loop alu 支持范围（只允许标量 params 槽 6/7 的 `param`；E_LOOP_EXPR_ROWPARAM）。
3. **分工/里程碑（§8）**：S1 已落盘（本笔记 + 15/15 PASS），API 现已冻结；`loopgen` 归 kc-elem，
   `xmnpu_p2_tmaloop.py` 归 kc-asm；loopgen 可直接 import（§4），不可改本模块 schema 或复制常量；
   S2 Step1 `alu_loop_v1` 生成器如需共享校验，请先与 kc-ir 协商独立模板（`template="alu_loop_v1"`
   目前会被 `E_LOOP_TEMPLATE` 拒绝）；`tma_loop_v1` emitter 在 `assert_generation_ready` 通过前必须拒绝
   （P-L2a PASS + guard 登记 + lead 放行前）。
4. **互斥/嵌套**：同意 `loop=` 与 `row_fallback` 同一节点互斥（建议在 GC/lowering 层显式报错而非
   静默择一；本模块没有 row_fallback 字段）；首版单循环、`depth=0`、无嵌套、`unroll=1`、`loop.slot`
   字段不存在。
5. **与 `xmnpu_tilegen.py` 关系**：`bin` 模块（行切分 + 外置尾部）可作为 `predication=external_nodes`
   的既有参考，但 loop 的 tail 策略 `tail_box` 待 P-L2a tail 探针；`advance` 偏移 vreg 方案与
   `TileBackend` 无关，属 kc-asm P-L2a 后端。

## 7. 本地验证与回归（本窗口）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_tileir_loop.py       # 15/15 PASS（11:36 复跑）
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only   # 51 checks PASS
tools/mlvenv/bin/python tools/test_xmnpu_compile.py           # 28 passed, 0 failed
tools/mlvenv/bin/python tools/xmnpu_tileir_loop.py --example  # generation_ready=false + blockers
```

- **未改既有共享文件**：GC `xmnpu_graph_compiler.py` / `xmnpu_tileir.py` / `xmnpu_tileir_ops.py` /
  `xmnpu_p2_tmaloop.py` / guard 均未由本 task 修改；新增文件单独 untracked，不在 P3 plan 路径上。
- 15 checks：positive parse/canonical/key；round-trip variants；aliases & normalization；kernel key
  invariants；plan args & guard contract；fail-closed gate（offline monkeypatch）；neg schema/template/
  name；neg tiling/compute；neg abi/count；neg advance；neg body/order；neg expr/params；neg predication；
  neg sync/sink；cli smoke。
- P3 冻结窗口：kc-model 11:32 通知 P3 真机队列后 kc-ir 于 11:33 停写 tools/；lead 11:35 选方案 B
  （3 个 P2 新文件加入 P3 快照排除列表），允许继续完成 task-90；P3 队列真机归 kc-model。

## 8. 限制与未解决项（fail-closed 清单）

- 仅 `tma_loop_v1`（2 TMA 描述符 A@0/C@2 + u64 count@4）建模；3 描述符、多 pass TMA、box>512、
  loop 内 sync7/sync3、prologue sync、per-iter sink、`advance` 重载描述符、`rowparam`、`mask`、
  `tail_policy` 别名、`sink` 对象均拒绝或仅 pending。
- `P-L2a` 真机（kc-asm task-87）与 guard `tma_loop_v1` 模板/SHA 登记（kc-guard2）未完成：
  模块常量默认 False，`assert_generation_ready` 一律 `E_LOOP_NOT_READY`；待 lead 真机窗口 PASS
  + guard 登记证据后由 kc-ir 更新常量并补 device 验证记录（不得自行翻转）。
- `alu_loop_v1` 模板尚未建模（等 kc-elem loopgen 字段评审）；`alu_loop_v1` 的 no-advance 语义、
  多循环/嵌套、多行/多 box tail、per-iter sink 均待后续模板与探针。
- schema 的 delta 对齐、row_stride 别名基址 16B 对齐、P-L2a 探针上限（width=512、stride≤8192）
  未全部在 schema 强制（部分在 guard_contract 中声明，由后端/guard 收紧）；后端实现前不得生成。
- 与 kc-asm `xmnpu_p2_tmaloop.py` 的探针字段对齐是基于其 11:27 消息与源码：2 desc A@0/C@2、
  count u64@4、KERNEL_ARG [0x0300,0x0302,0x0304]、width=512/stride=2048/box=512、sync 顺序；
  实际 ELF plan 字段（p2 维度、buf 大小等）由 kc-asm 生成器与本契约联调确认（本模块不生成 plan/ELF）。
- 尚未改 GC（无 `loop=` 接入）、未接 guard SHA allowlist；S4–S5 由 kc-elem/kc-guard2/kcmodel +
  lead 放行。

## 9. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_tileir_loop.py
tools/mlvenv/bin/python tools/xmnpu_tileir_loop.py --example
tools/mlvenv/bin/python tools/xmnpu_tileir_loop.py --guard-contract --example
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only
tools/mlvenv/bin/python tools/test_xmnpu_compile.py
```

## 10. 证据与关联笔记

- kc-asm P-L2a 探针（11:22/11:27）：`tools/xmnpu_p2_tmaloop.py`、`tools/test_xmnpu_p2_tmaloop.py`
  （246 PASS）、`notes/xmnpu-p2-tmaloop.md`、`artifacts/xmnpu/p2tmaloop/probe_ProbeTmaLoopF32_9f5e68adb1.elf`
  （sha 9f5e68adb1…；LOCAL-ONLY，未触设备）。
- kc-elem 设计：`notes/xmnpu-p2-loopgen-design.md`（11:10）；评审结论见 §6。
- 基准：`notes/xmnpu-p2-tileir-interface.md`（§1–§9；本任务追加 §10 指针）。
- 实际输出/API：`tools/xmnpu_tileir_loop.py --example`；evidence 测试 15/15 PASS（11:36）；
  `tools/xmnpu_tileir_ops.py --local-only` 51/51 PASS；`test_xmnpu_compile.py` 28/28 PASS。
