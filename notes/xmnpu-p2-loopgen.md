# xmnpu P2 LoopGen（S2，task-91）：`alu_loop_v1` 同构生成 + `tma_loop_v1` fail-closed

日期：2026-12-22（11:20–11:40）  Owner：kc-elem  Task：task-91（S2）
状态：**离线落盘 PASS；未触设备；guard 契约待 kc-guard2 复核入册**。默认路径与既有 15 模型
plan 零变化。设计稿见 `notes/xmnpu-p2-loopgen-design.md`（§4.3/§7/§11 已回填 P-L2a 与实施记录）。

## 0. 结论摘要

- 新增 `tools/xmnpu_tileir_loopgen.py`（~820 行）、`tools/test_xmnpu_tileir_loopgen.py`（~800 行）、
  本笔记。**未改** `tools/xmnpu_graph_compiler.py`、`tools/xmnpu_tilegen.py`、`tools/xmnpu_tileir*.py`、
  `tools/xmnpu_guard.py`、`tools/xmnpu_p2_probes.py`，未提交。
- `alu_loop_v1`（档 A，唯一 supported 模板）：按 P-M1-loop 已验证的 copyKernel 计数循环骨架生成
  **同构** ELF；默认参数生成字节 = 已真机 PASS 的 `probe_aluLoopProbe_6502085dd8.elf`
  （48w / 384B text / 1696B；sha256 `6502085d…22ba2`）；非默认 `init/step` 只改 word0/1 两个
  `movi_v` 立即数（其余 46 words 逐字同骨架），不引入任何新 ISA 编码。
- `tma_loop_v1`：P-L2a（kc-asm task-87）尚未真机验证；`supports("tma_loop_v1")==False`，
  `validate/emit/compile` 均抛 `LoopGenError(code="E_TMA_LOOP_UNVERIFIED")`，不生成 ELF。
- compile-time 展开：`compile_loop(TileProgram)` 按 `loops_mode="expand"` 委派
  `xmnpu_tilegen.compile_tile_program`（与直接调用字节相同）；`demo_add_f32(3,512)` 与
  `loop_step`（serial 3×(2,5,8) + unroll 2）冻结 ELF sha 与既有测试一致。
- 对齐/互斥：`validate_alignment` 与 row_fallback 的 `E_ROW_ALIGN` 同语义
  （`(width*elem_bytes) % 16 != 0` 拒绝）；`limit rows*width <= 1024`；
  `row_fallback` 与 `loop`/`tile_loop` 同节点互斥 → `E_LOOP_ROW_FALLBACK_CONFLICT`。
- 测试：`test_xmnpu_tileir_loopgen.py` 默认 **300 PASS / 0 FAIL**；`--full` **316 PASS / 0 FAIL**
  （额外 15 模型冻结 plan sha 与 P4 期望逐一相同，~25s）；`--selftest` 40 checks；QA **26/26 PASS**。

## 1. 文件与 API

### 1.1 `tools/xmnpu_tileir_loopgen.py`

常量（节选）：
- `LOOPGEN_VERSION="p2-loopgen-s2"`；`TEMPLATES=("alu_loop_v1","tma_loop_v1")`；
  `SUPPORTED_TEMPLATES=("alu_loop_v1",)`；`TMA_LOOP_VERIFIED=False`；
  `TMA_LOOP_BLOCKERS=(2 条：P-L2a 未真机验证 + 无 guard 模板)`。
- ABI：`ALU_LOOP_ABI="alu_vmem_loop_u64_slot4"`；
  `TMA_LOOP_ABI_CANDIDATE="tma_loop_u64_slot4_3desc_candidate"`（仅作拒绝标记，不可 emit）。
- P-M1 基线：`ALU_LOOP_BASELINE_SHA256=6502085dd8f7…22ba2`、`ALU_LOOP_BASELINE_KERNEL="aluLoopProbe"`、
  `ALU_LOOP_BASELINE_MODULE="kc.alu.loop.mida"`、`ALU_LOOP_WORDS=48`、`ALU_LOOP_ELF_BYTES=1696`、
  `ALU_LOOP_COUNT_SLOT=4`、`ALU_LOOP_COUNT_KIND="u64_argv4"`、`ALU_LOOP_DEFAULT_LEN=8`、
  `ALU_LOOP_MAX_LEN=1024`、`ALU_LOOP_BUF_BYTES=4096`、`ALU_LOOP_K_ARG=make_arg([0,2,4],dtype=3)`、
  `ALU_LOOP_DEFAULT_INIT_BITS=0`、`ALU_LOOP_DEFAULT_STEP_BITS=0x3F800000`、
  `ALU_LOOP_LAUNCH={"block":(128,1,1),"dispatch":(1,1,1),"traversal":1,"shared":0x20000}`。

数据类 / 后端：
- `LoopCount(kind="u64_argv4", slot=4, value=8)`；解析：`resolve(override=None)`，1..1024（含边界）。
- `LoopTiling(rows=1, width=8, elem_bytes=4, in_dtype="f32", out_dtype="f32", row_stride_bytes=None)`。
- `AluHook(init_bits=0, step_bits=0x3F800000)`（也可经 spec 用 `init_f32/step_f32`）。
- `LoopSpec(template="alu_loop_v1", abi=ALU_LOOP_ABI, count=LoopCount(), tiling=LoopTiling(),
  alu=AluHook(), advance={"kind":"none"}, predication={"kind":"none"}, row_fallback=False,
  loop_var="i", depth=0)`。
- `LoopEmit(spec, elf_bytes, elf_sha256, elf_name, kernel_name, module_name, k_arg, abi, template,
  loops_mode, launch, notes)`；`plan_args(length=None, out_name="out", in_name="in")` →
  `["arg=ptr:out","arg=ptr:in","arg=u64:<len>"]`；`interpret(length=None,buf_bytes=4096)`；
  `summary()`（JSON 化摘要，不含 ELF bytes）。
- `LoopBackend(name="loopgen", version=...)`：`supports(template_or_spec=None, loops_mode=None)`、
  `status()`、`compile(spec)`。
- `validate_loop_spec(spec)` → 规范化 `LoopSpec`；`validate_node_loop(node)`；
  `check_row_fallback_conflict(node)`；`validate_alignment(width, elem_bytes=4, row_stride_bytes=None)`。
- `emit_alu_loop(spec=None)` → `LoopEmit`；`interpret_alu_loop(spec=None, count=None, buf_bytes=4096)`；
  `alu_loop_plan_args(length=None, out_name="out", in_name="in")`。
- `validate_alu_loop_words(words48)` / `validate_alu_loop_elf(elf_bytes)` → info dict
  （sha/words/text_bytes/kernel/module/k_arg/abi/init_bits/step_bits/branch targets/is_pm1_default）。
- `compile_loop(program, loops_mode=None)`：`TileProgram` → 委派
  `xmnpu_tilegen.compile_tile_program(program, "expand")`；`LoopSpec`/dict → 仅
  `loops_mode in (None,"alu_kernel")` 走 `emit_alu_loop`；其他抛 `E_LOOP_MODE/E_LOOP_PROGRAM`。
- `selftest(verbose=False)`（40 checks）；CLI：`--selftest` / `--summary` /
  `--emit-elf DIR [--init-f32 X --step-f32 Y]`。
- 错误码：`E_LOOP_TEMPLATE`、`E_TMA_LOOP_UNVERIFIED`、`E_LOOP_ROW_FALLBACK_CONFLICT`、`E_LOOP_ABI`、
  `E_LOOP_COUNT_SLOT`、`E_LOOP_COUNT_VALUE`、`E_LOOP_DTYPE`、`E_LOOP_TILING`、`E_ROW_ALIGN`、
  `E_LOOP_ADVANCE`、`E_LOOP_PREDICATION`、`E_LOOP_ALU_BITS`、`E_LOOP_BRANCH`、`E_LOOP_SYNC`、
  `E_LOOP_TMA_IN_ALU`、`E_LOOP_PADDING`、`E_LOOP_BODY`、`E_LOOP_MODE`、`E_LOOP_PROGRAM`、`E_LOOP_ARG`、
  `E_LOOP_COUNT_SLOT`、`E_LOOP_TEMPLATE`。

### 1.2 `ALU_LOOP_WORD_LAYOUT`（resolved 48 words，P-M1 逐字）

| idx | 内容 |
|---|---|
| 0 | `movi_v(4, init_bits)`（默认 0x00000000） |
| 1 | `movi_v(12, step_bits)`（默认 0x3F800000=1.0） |
| 2 | `sync(1,0,0,1)`（pre_prologue 结尾） |
| 3–10 | copyKernel 头（d02/13 count 读等；非消歧位，逐字固定） |
| 11 | count 读 `d02/13 low=0x6004 reg=0`（slot4；**slot8 即 0x6008 拒绝**） |
| 12–17 | copyKernel 指针流/loop 头 |
| 18 | `d44/02` 早退（low=+16 → target 34；改 33/35 拒绝） |
| 20 | load `a00/30`（T=0，f32；`low=0x04100000`） |
| 21 | ALU hook：`602/01` add（`v4 = v4 + v12`，mode=1） |
| 22 | `sync(1,0,0,1)` |
| 23 | ALU hook：`vec_move_512(reg=0, src=4)`（v0←v4） |
| 24 | `sync(1,0,0,1)` |
| 25 | store `a20/30`（T=0；`low=0x04100000`） |
| 26–31 | copyKernel 尾（d20、d02/06、d02/13 常量） |
| 32 | count 更新 `d02/13 low=0xC004 reg=0`（slot4） |
| 33 | `d4c/02` 回跳（low=-13 → target 20） |
| 34 | `d00/21 low=0x80F7 reg=0`（s247 epilogue） |
| 35 | `d40/01` EXIT |
| 36–47 | NOP 对齐 padding（12 words） |

非默认 recipe：仅 0/1 两词变化（`movi_v` 低 32 位为 f32 位型）；kernel/module 名固定为
`aluLoopProbe` / `kc.alu.loop.mida`（与 P-M1 相同；`E.elf_name` 按 sha 前 12 位，默认
`loop_alu_6502085dd8f7.elf`，非默认示例 `loop_alu_350bd9127601.elf`）。

校验器规则（`validate_alu_loop_words`）：
- 必须 48 words（其他长度 `E_LOOP_TEMPLATE`）；
- word0/word1 形状必须是 `movi_v(4,imm)`/`movi_v(12,imm)`，否则 `E_LOOP_ALU_BITS`；其余 46 words
  与按该 imm 重建的 resolved skeleton **逐字相同**，差异按位置报专门错误码：
  idx 11/32→`E_LOOP_COUNT_SLOT`；idx 18/33→`E_LOOP_BRANCH`；idx 20/25→`E_LOOP_BODY`；
  idx 2/22/24→`E_LOOP_SYNC`（sync7/3/4 均拒）；idx 21/23 若 op∈{0x800,0x820,0xc00}→
  `E_LOOP_TMA_IN_ALU`，其他→`E_LOOP_BODY`（改 ALU op/move hi16 拒绝）；idx≥36 非 NOP→
  `E_LOOP_PADDING`；其他 idx→`E_LOOP_TEMPLATE`（含替换 d44/d4c 为非分支、改 epilogue）。
- 动态验证：`d44/02`@18 的 sign20 target == 34（`18 + 16`）；`d4c/02`@33 target == 20
  （`33 - 13`）；count 读/更新 low 为 `0x6004/0xC004`。
- `validate_alu_loop_elf`：MidaElf 必须恰好 1 kernel；kernel=`aluLoopProbe`、module=
  `kc.alu.loop.mida` 否则 `E_LOOP_TEMPLATE`；`k_arg==000302030403` 否则 `E_LOOP_ARG`；
  `k_abi==101000002026000018000000` 否则 `E_LOOP_ABI`；`k_info==000000000000000004040000`
  否则 `E_LOOP_TEMPLATE`；text 必须 384B/48 words 否则 `E_LOOP_TEMPLATE`；再走 words 校验；
  默认 recipe 的 sha 必须等于 P-M1 基线（防 accidental drift）。

### 1.3 冻结默认摘要（`--full` 验证对象）

| 项目 | ELF name | sha256 | 说明 |
|---|---|---|---|
| `demo_add_f32(3,512)`（tilegen 默认 off） | `tile_7577f26ec6e3.elf` | `dc44b5373e3d46020c8b8e9133596f24dbbb9e03001ef35b0dc9b33cc353a226` | 与 tilegen 直调逐字节 |
| `loop_step`（serial 3×{2,5,8}+unroll2） | `tile_d8284998ef27.elf` | `913cb912f00dc1c2c22f97f4f21b6416c8b6f78c97f31881fa722052dc69f7c0` | expand 委派，节点 s_2/s_5/y |

15 个 P4 冻结模型 plan sha（`xmnpu_e2e_model.py --dry-run --json` 全量 dry-run，off 13 个 +
tileir 2 个）均与 `artifacts/xmnpu/models/reports/p4_device_20261222_100852.json` 的
`plan_sha256_expected` 相同（mnist `5c650c47…`、mobilenetv2 `04a6102f…`、densenet121
`74a6edaf…`、googlenet `b89729e8…` 等；完整表在测试 `FROZEN_PLANS`）。

## 2. 测试与证据

命令：
```bash
tools/mlvenv/bin/python tools/xmnpu_tileir_loopgen.py --selftest        # 40 checks PASS
tools/mlvenv/bin/python tools/test_xmnpu_tileir_loopgen.py               # 300 PASS / 0 FAIL
tools/mlvenv/bin/python tools/test_xmnpu_tileir_loopgen.py --full        # 316 PASS / 0 FAIL (~25s)
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py            # 26/26 PASS (40s)
```
覆盖分组（300 项）：默认身份 vs `artifacts/xmnpu/p2probes/probe_aluLoopProbe_6502085dd8.elf`
字节/ sha / 48w / branch targets / plan args / launch extra / LoopEmit helpers；解释器（顺序 f32 累加、
init/step 精度反例 `1.0 + 1e8` 序列不同于公式 `init+k*step`、边界长度 1/2/5/8/17/257/511/512/513/1024、
尾部零填充、buf 校验）；plan args（1..1024、默认 8、越界/非 int/float/bool 拒绝、spec 值/override）；
supports/fail-closed（tma/unknown/tilegen expand、`E_TMA_LOOP_UNVERIFIED`、`E_LOOP_TEMPLATE`、
`E_LOOP_ABI`）；expand 委派与冻结摘要、GC/tilegen 源码不含 loopgen 引用；对齐/互斥/tiling/dtype/
advance/predication/loop_var/depth/alu bits；静态校验（默认 + 非默认 1.0/0.5、bits/f32 等价、特殊
bit pattern NaN/Inf/-0.0、45+ 变异：slot8 读/写、u32/slot0、d4c 19/21、d44 33/35、sync7/3/4、
a00/a20/c00 TMA、load/store reg/low/b4、ALU hook sub/hi16、NOP padding 38/47、word0/1 形状、分支
NOP、word34 改 op、47/49/0 words、ELF arg/abi/info/kernel/module/text 38w/garbage/2-kernel）；
CLI `--selftest/--summary/--emit-elf`（默认与非默认）。

## 3. guard 契约需求（给 kc-guard2；当前 guard 尚未含 loopgen 模板）

### 3.1 生成 ELF 指纹（待入册）

| 名称 | 文件 | sha256 | 备注 |
|---|---|---|---|
| ALU loop 默认 | `loop_alu_6502085dd8f7.elf` | `6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2` | 与 P-M1 已真机 PASS 的 `probe_aluLoopProbe_6502085dd8.elf` **逐字节相同**（1696B；48w/384B；kernel `aluLoopProbe`；module `kc.alu.loop.mida`；`k_arg=000302030403`；`k_abi=101000002026000018000000`；`k_info=000000000000000004040000`） |
| ALU loop 非默认示例 | `loop_alu_350bd9127601.elf` | `350bd91276010ee8d8955c205aef906aa84f46b4445a337de92d25c7643b39a2` | init=1.0/step=0.5；仅 word0/1 不同，其余 46w 同；同名/同 ABI；1696B |

临时目录（未进仓库）：`/tmp/kc_elem_work/loopgen_s2/`（两个 ELF、`default_summary.json`、
`nondefault.log`、示例 plan）。示例 plan 文本：
```
buf out 4096 zero
buf in 256 zero
node n0 loop_alu_6502085dd8f7.elf aluLoopProbe arg=ptr:out arg=ptr:in arg=u64:8
```
（执行期 `extra` 由调用方设 `block=128,1,1 dispatch=1,1,1 traversal=1 shared=0x20000`；
`arg` 顺序 out,in,count——与 P-M1 设备 PASS 的 `pm1_alu_loop.xkg` 相同。P-M1 已知：len=8 已真机
PASS；其他 len/init/step/非默认 recipe 及 GC 封装的新 module 名均待 lead 窗口。）

### 3.2 模板建议（沿用 P-M1 已验证件；待 kc-guard2 落契约）

- 模板名：`alu_loop_v1`（或给 `alu_loop_6502085dd8f7` 单独的 ELF review；两份 ELF 可分别审核）。
- metadata 精确要求：`kernel=aluLoopProbe`、`module=kc.alu.loop.mida`、`info=7`、`k_arg=000302030403`、
  `k_abi=101000002026000018000000`（与 P-M1 注释/guard §9.34 一致）。
- 文本：必须 48 words/384B（1696B ELF）；word0/1 仅允许 `movi_v(4,u32)`/`movi_v(12,u32)` 形状
  （若 guard 只想放行默认，可再限定 low=0/0x3F800000）；其余 46w 与 P-M1 逐字相同（除动态分支
  目标校验：`d44/02@18` target==34、`d4c/02@33` target==20；count 读/写 low=0x6004/0xC004；
  `d00/21` epilogue@34、`d40/01` EXIT@35、36..47 全 NOP）。
- 计划级：`arg=ptr:out arg=ptr:in arg=u64:N`（1≤N≤1024）；无 TMA/extra 默认 `block=128,1,1`。
- 负例清单（建议由 guard2 实现并测试，对应 `ALU_LOOP_NEGATIVES`）：count slot8（word11 0x6008 /
  word32 0xc008）、u32 count（0x6000/0xc000 或 slot0）、d4c target 19/21、d44 target 33/35、
  非 d60/01 sync（含 body sync7/3/4）、body 混 TMA（a00/a20/c00/sync4）、load/store/ALU hook 改、
  op/meta/arg 改、非 48w、NOP padding 非零、kernel/module/arg/abi 改、与 row_fallback 同时；
  tma_loop_v1 任何输入应 FAIL（未入册，无模板）。

## 4. 与 kc-guard2 §9.34 的对应

- 两层命名与分离：`alu_loop_v1`（唯一 supported）/ `tma_loop_v1`（P-L2a 前 `supports=False`、
  `E_TMA_LOOP_UNVERIFIED`）已实现；`LoopSpec` 的 `template/abi/count/tiling/alu` 与设计 §3 一致。
- 严格固定 P-M1 48w 骨架/长度：`validate_alu_loop_words` 对任何非 0/1 word 的改动都报错；没有变长
  hook；dynamic branch target 固定 34/20；count 仅 slot4；不允许任何新 op/sync/TMA。
- 互斥：`check_row_fallback_conflict` + `validate_node_loop` 覆盖 `loop`/`tile_loop` 与
  `row_fallback`/`row_fallback_cfg`/`cfg.row_fallback` 同节点冲突（`E_LOOP_ROW_FALLBACK_CONFLICT`）。
- 对齐：`E_ROW_ALIGN`（16B 倍数，`row_stride` 必须 contiguous 且对齐）；`W=7` 等拒绝。
- 白名单流程：UNREGISTERED 状态——本笔记提供两个 ELF 指纹给 kc-guard2 复核入册；未发任何真机
  plan/ELF，未改 guard.py。

## 5. P-L2a 更新与 `tma_loop_v1` 阻塞

kc-asm task-87 已落盘（11:25）：`tools/xmnpu_p2_tmaloop.py` + 测试 246 checks PASS +
`notes/xmnpu-p2-tmaloop.md` + `artifacts/xmnpu/p2tmaloop/probe_ProbeTmaLoopF32_9f5e68adb1.elf`
（sha `9f5e68adb1…`，47w/2040B）+ `pl2a_tmaloop.xkg`。要点（detail 见 kc-asm 笔记）：
- **ABI：2 描述符 A@slot0 / C@slot2 + count@slot4**（`k_arg [0x0300,0x0302,0x0304]`，同 v1
  sreg32/vreg16/dsmem128/control 0x2630/mode 0x18/info 7）；不是 3 TMA + count 冲突 ABI；
  3 描述符循环需另探针。
- **`d4c/06` 是 stock 固定段终止 marker**，不是分支/屏障，也不是循环结束必需；循环尾用 `d02/13 0xc004`
  + `d4c/02` 回跳，末轮落出后 `SYNC7(1,0,0,7)`+`SYNC3(2,0,0,3)`→`d00/21`→EXIT；循环内不需/不得加
  `d4c/06`；循环内 `d02/06`（VMEM 指针流专用）禁止；`d02/13` 可与 TMA 共存待 P-L2a 真机。
- **每轮同步**：`a00`(f32 T=4 偏移 vreg，low=0x04104000)→`d60/01 b5l=4`→f32 ALU(`602/01`)→
  `d60/01 b5l=1`→偏移推进(`602/14 v4/v5 += delta`)→`a20`(T=0,v0=C 偏移,low=0x04100000)；
  不每轮加 SYNC7/3（只在循环后一次）；初版 `sink=epilogue`、单 pass 单 body、advance 仅 ALU 偏移。
- P-L2a 目前仅离线：guard strict 因 `d60/01 b5l=4` 未登记 FAIL；已发 kc-guard2 契约待登记，
  真机待 lead 窗口后由 kc-asm 跑。`tma_loop_v1` 在 P-L2a 真机 PASS + guard 模板前保持
  `supports=False`/`E_TMA_LOOP_UNVERIFIED`；设计稿 §4.3 已按上述更新（候选 ABI 作废记录保留）。
- **12:16 真机结果（12:37 追记）：P-L2a FAIL**（c 全零 vs expected；runner rc=0、StreamSync/
  DeviceSync=0、健康正常）。离线根因见 §11（缺 TMA 描述符 setup/触发，非窗口/绑定槽本身）。
  task-93（kc-asm P-L2a v2，完整 TMA setup，新目录 `artifacts/xmnpu/p2tmaloop_v2/`）已建；
  `tma_loop_v1` 继续 fail-closed（`TMA_LOOP_VERIFIED=False`），待 v2 设计只读复核与真机 PASS。

## 6. 未决 / 下一步

1. **kc-guard2**：复核本笔记 §3 的 ELF 指纹与 `alu_loop_v1` 模板/负例；落 guard 后回告。
2. **kc-ir task-90（12:00 已适配）**：loopgen 已 import `xmnpu_tileir_loop as TL`；`supports`
   对 kc-ir loop 返回 False、`compile_loop`/`validate_loop_spec` 抛 `E_TMA_LOOP_UNVERIFIED`
   （detail 带 `generation_blockers()`）、非法 kc-ir 程序映射 `E_LOOP_INVALID`（保留 diagnostics）；
   见 §9。`alu_loop_v1` 不进 kc-ir 的 `parse_loop`（独立 schema + `source`）。
3. **lead**：S2 离线交付汇报；是否提 S3/S4/task 后续；真机窗口（本 ELF 已与 P-M1 字节相同，
   非默认 recipe 与 GC module 封装若上机需新窗口+guard 复核）。
4. **S4 `tma_loop_v1`**：等 P-L2a 真机 PASS + guard 契约；再实现 emitter/更新 `TMA_LOOP_VERIFIED`。
5. **GC 集成 S5**：opt-in `loop=` 字段/最小 hunk 待 lead 另排（本次未改 GC）。

## 7. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_tileir_loopgen.py --full
tools/mlvenv/bin/python tools/xmnpu_tileir_loopgen.py --emit-elf /tmp/loopgen_check
sha256sum /tmp/loopgen_check/*.elf
```

## 8. 修订记录

- 11:20–11:35：起草 `xmnpu_tileir_loopgen.py`（API/校验/解释器/后端/CLI/selftest）与
  `test_xmnpu_tileir_loopgen.py`；修复 resolved-word 基线（`A.kernel_def(...).text` 才会 resolve
  分支标签）、numpy 比较、prefix 断言、`align=0` 截断 mutation 等。
- 11:36：默认 300 PASS；`--full` 316 PASS（15 模型冻结 sha）；11:38 QA 26/26 PASS。
- 11:39：更新 `notes/xmnpu-p2-loopgen-design.md`（§4.3 P-L2a 更新、§7 item3/4、§11）。
- 11:40：本笔记落盘；待发 kc-guard2/lead。

## 9. kc-ir task-90 接口适配与 `--full` 报告隔离（S2.1，12:00–12:02）

- **适配落盘**（`tools/xmnpu_tileir_loopgen.py`，与 kc-ir m11305 约定一致）：
  - `is_kcir_loop(obj)` 识别 `TL.LoopProgram`/canonical dict（schema 或 template=tma_loop_v1 +
    tiling + body）；`parse_kcir_loop(obj, allow_pending=False)` 捕获 `TL.LoopIRError` →
    `LoopGenError("E_LOOP_INVALID", detail)`（保留 diagnostics code/path/message）。
  - `supports(kcir)` 校验通过仍 False；`compile_loop(kcir)`/`validate_loop_spec(kcir)` 抛
    `E_TMA_LOOP_UNVERIFIED`（detail `kc-ir loop <name> (<template>) is blocked: <blockers>`；
    kc-ir 校验先于 `normalize_spec`，避免 `advance` list 触发 dict() 裸 ValueError）；
    `validate_loop_spec` 对 `source=="xmnpu_tileir_loopgen"` 包装解包；非 kcir 非法
    advance/predication → `E_LOOP_PROGRAM`，不泄露 ValueError。
  - `kcir_loop_status(obj)`（template/kernel_key/kernel_name/elf_name/canonical_hash/
    generation_ready=False/blockers/pending_features）与 `cross_module_contract()`
    （只读对齐摘要：kc_ir flags/example key、supports_kcir_example=False）。
  - `LoopEmit.kernel_dict()/canonical_json()/kernel_hash()/canonical_key()`：
    schema `xmnpu-tileir-loop-alu-v1`（独立，不与 `xmnpu-tileir-loop-v1` 混用）、
    `source:"xmnpu_tileir_loopgen"`；key = `loop:alu_loop_v1:<sha256(kernel canonical JSON)>`
    （含 template/abi/tiling width+dtype+4B/alu init+step/loop/count slot4/kernel meta；
    不含 count 值、名字、ELF bytes）。默认 key 例：
    `loop:alu_loop_v1:8d6461a897d271f15d05ac0878c973e20d974a83f779bab800eb6aee86ad98e6`。
  - `LoopEmit.plan_args_dict(length, out_name, in_name)`：仿 kc-ir `loop_plan_args` 字段，
    含 `kernel_key`（`canonical_key` 别名）、`kernel_hash`、`elf_name`、`args`、`k_arg`、
    `k_arg_raw`、`count{kernel_key_includes_value:false, immediate_or_arg:"u64@slot4"}`、
    `device_verified`（仅默认 SHA 为 True）、`guard_registered:false`、
    `generation_ready:true`、`blockers`（待 guard 注册）、`note`（不在 parse_loop 范围）。
  - `LoopEmit.guard_contract()`：仿 `TL.loop_guard_contract` 顶层形状
    （schema/template/abi/status/device_verified/guard_registered/kernel_key/elf_* +
    abi_contract/tiling_contract/template_recipe/static_checks/negative_tests/
    sha_policy/pending_evidence/expected）；顶层键完全覆盖 kc-ir 合同的核心键。
  - 不改 kc-ir `parse_loop` 范围、不翻转 `TMA_LOOP_V1_DEVICE_VERIFIED/GUARD_REGISTERED`；
    `xmnpu_tileir_loopgen.py` 不写 kc-ir 文件。
- **测试**：`test_xmnpu_tileir_loopgen.py` 增 `test_kcir_interop()`（74 项断言：kc-ir
  LoopProgram/dict 拒绝码、bad count slot8→E_LOOP_INVALID、advance list/row_fallback 无裸
  ValueError、cross_module_contract、plan_args_dict/guard_contract 契约、count 值不入 key、
  tiling width/init 入 key、non-default device_verified False、kc-ir 拒绝 loopgen schema）。
  默认 **374 PASS / 0 FAIL**；`--full` **391 PASS / 0 FAIL**。
- **`--full` 事故修复（lead 11:52 指出）**：原 `test_frozen_plans()` 调 `xmnpu_e2e_model.py
  --dry-run` 未传 `--no-report`，11:36 把 15 份 `models/reports/m1_*.json` 覆盖为 dry_run
  （lead 已从 P4 队列子报告恢复、备份 `/tmp/m1_dryrun_backup_1136`）。12:02 修复：子进程加
  `--no-report --report-dir <tmp>/reports --work-root <tmp>/work`（`tempfile.mkdtemp`，finally
  清理），并在测试内对 `models/reports` 做前后快照断言（`--full e2e dry-run leaves
  models/reports untouched`）；复跑 `--full` 后 93 个 `m1_*.json` 的 size/mtime_ns/sha 逐项
  不变（`/tmp/kc_elem_work/reports_{before,after}.txt` diff 为空）。
- **文件 sha**（12:03）：`tools/xmnpu_tileir_loopgen.py` sha `ae1c6168396e7cf4…`（67KB 左右），
  `tools/test_xmnpu_tileir_loopgen.py` sha `e820a5476cc91e8e…`。
- **待办**：kc-guard2 注册 `alu_loop_v1`/SHA 后标 task-91 complete；`tma_loop_v1` emitter 待
  P-L2a 真机 PASS + kc-ir 模板冻结；P2 生成能力清单待写。

## 10. `tma_loop_v1` 离线草稿生成器（P-L2a 冻结模板；fail-closed；12:26 追加）

- **状态**：P-L2a（kc-asm task-87/72）冻结 ELF `probe_ProbeTmaLoopF32_3bc935fea2.elf`
  sha256 `3bc935fea2056d05cdfce92e67db812aa572fcf470f0c3276a093ed4b80500f6`（49 源字 /
  64 补齐字 = 512B 文本 / 2040B ELF），plan `pl2a_tmaloop.xkg` sha256
  `1630b95a39172dd33333b6029f25c405c43a994679fe6068dd3e500e61ddf5da`；12:16 真机单次结果
  **FAIL**（RUNNER_RC=0、StreamSync/DeviceSync=0、健康正常，但 c 4096B 全零 vs expected
  sha `26df46c0…`）。`tma_loop_v1` 保持未验证（`TMA_LOOP_VERIFIED=False`），不得按 PASS 放开。
- **本模块新增（loopgen 侧离线草稿）**：
  - 常量：`TMA_LOOP_BASELINE_SHA256`、`TMA_LOOP_BASELINE_PLAN_SHA256`、
    `TMA_LOOP_BASELINE_KERNEL="ProbeTmaLoopF32"`、`TMA_LOOP_BASELINE_MODULE="probe_p2_tmaloop.mida"`、
    `TMA_LOOP_WORDS=49`、`TMA_LOOP_PADDED_WORDS=64`、`TMA_LOOP_TEXT_BYTES=512`、
    `TMA_LOOP_ELF_BYTES=2040`、`TMA_LOOP_WIDTH=512`、`TMA_LOOP_DEFAULT_STRIDE_BYTES=2048`、
    `TMA_LOOP_DEFAULT_ADDEND_BITS=0x3F800000`、`TMA_LOOP_D4C06_WORD=0xD4C00F0600000000`、
    `TMA_LOOP_D4C06_INDEXES=(28,44)`、`TMA_LOOP_COUNT_SLOT=4`、
    `TMA_LOOP_DRAFT_ABI="tma_loop_u64_slot4_2desc_tma"`、`TMA_LOOP_SCHEMA="xmnpu-tileir-loop-tma-v1"`、
    `TMA_LOOP_K_ARG=make_arg_raw([0x0300,0x0302,0x0304])`（k_arg `000302030403`）、
    V1 ABI（sreg32/vreg16/dsmem128/control 0x2630/mode 0x18/info 7）。
  - 数据/生成：`TmaLoopSpec(addend_bits,stride_bytes,width=512)`、
    `validate_tma_loop_spec`（只接受编译期常量；拒绝 row_fallback/未知字段/运行时 body/count；
    width 必须 512；stride ∈ [2048,8192] 且 4 对齐；addend u32）、`build_tma_loop_words`（49 字，
    与冻结模板逐字相同）、`build_tma_loop_elf`（返回 `(bytes, sha)`；默认 = P-L2a ELF）、
    `tma_loop_plan_args(count, in, out)`（A gid0→C gid1→u64 顺序，p1/p2/p3 = `512,count,1` /
    `512,count,1,1` / `512,1,1,1`）、`build_tma_loop_plan(elf_name,count)`（与 P-L2a plan 逐字节一致）、
    `interpret_tma_loop(spec,count,inputs)`（numpy `out[r,i]=f32(in+addend)`；窗口越界/形状错误报
    `E_LOOP_TILING`；默认 count 2，窗口上限 `1 + (8192-2048)//stride`，默认 4）。
  - `TmaLoopEmit` + `emit_tma_loop(spec, allow_unverified=False)`：默认（`TMA_LOOP_VERIFIED=False`）
    抛 `E_TMA_LOOP_UNVERIFIED`；`allow_unverified=True` 仅供离线逐字节测试（`device_verified` 恒 False，
    notes 提示 P-L2a FAIL）。方法：`plan_args`/`plan`/`interpret`/`kernel_dict`（schema
    `xmnpu-tileir-loop-tma-v1`，含 ABI desc slots、tiling、markers、kernel meta）/`canonical_key`
    （`loop:tma_loop_v1:<sha256(kernel json)>`）/`guard_contract`（status
    `draft_pending_probe_fix_and_guard_registration`，device_verified/guard_registered False，
    列出 2 blockers、禁用 d4c/06 额外/分支屏障、f00、d02/06、d54、d44/04、>2 desc、box>512）。
  - `validate_tma_loop_words/elf`：逐字模板校验 + 结构校验（前缀 stock copyKernel 15 字；
    d4c/06 恰在 28/44；a00@29、a20@35；c00 binds@16..19；body 仅允许 sync 30/32/42/43；
    禁 f00/d54/d44/04/d02/06；d44 早退目标 45、d4c/02 回跳目标 29；49..63 NOP 补齐；
    默认必须等于 P-L2a ELF sha/2040B）。`tma_loop_status()` 增 draft_generator_ready/baseline sha/
    d4c06_indexes/device_status="FAILED_ZERO_OUTPUT_PENDING_FIX"；`blockers` 仍 2 条（P-L2a 失败语义
    + 无 guard 模板）。`supports("tma_loop_v1")`、`compile_loop`、`validate_loop_spec` 保持 fail-closed。
- **测试**（`tools/test_xmnpu_tileir_loopgen.py::test_tma_loop_draft`）：约 120 断言——默认阻断、
  草稿 ELF/plan 与在盘 P-L2a 逐字节一致、ELF 结构、count/窗口边界、interpret 对拍（count1/2、
  非默认 addend/stride）、kernel_dict/guard_contract、窄输入负例（未知字段、运行时 body/count、
  row_fallback、width/stride/addend/template/abi 非法）、字突变负例（缺/多 d4c/06、f00、d54、
  d44/04、d02/06、改 a00/a20、d44/d4c 目标、ALU hook、count slot8、counter setup、NOP 补齐、
  body 额外 sync）。默认 **479 PASS / 0 FAIL**；`--full` **496 PASS / 0 FAIL**（15 模型冻结 plan
  未变）。
- **文件 sha（12:25）**：`tools/xmnpu_tileir_loopgen.py` sha256
  `df58b36e6354fbfb3f559181fa6f87b375f7ad05ca4961d90aa8f323c1d781cd`（89561B）；
  `tools/test_xmnpu_tileir_loopgen.py` sha256
  `6b412531fcaa6b13e6674fd6fd7e6072121374f4c5f9a8b2e555cf891767d3ab`（62813B）；
  `notes/xmnpu-p2-gen-capability.md` sha256 `a6b6fa15…`（见 lead 汇报）。
- **待办**：P-L2a 根因离线排查（kc-asm/kc-ir/guard2 协作；不在冻结文件改字节）；若修正探针
  PASS 再谈 kc-guard2 注册模板与广义 TMA-in-loop（多行/尾块/K-loop）。本生成器不触设备、
  不被 GC/compile 路径调用。


## 11. P-L2a FAIL 根因与 fail-closed 状态更新（12:37–12:55）

- **事件**：kc-asm 12:16 单次真机 `pl2a_tmaloop.xkg`（ELF `probe_ProbeTmaLoopF32_3bc935fea2.elf`,
  sha `3bc935fe…`）FAIL：runner 健康、rc=0、StreamSync/DeviceSync=0，但输出 c 4096B 全零
  （expected sha `26df46c0…`，predicted `out[r,i]=f32(in+1)`）。`notes/xmnpu-p2-tmaloop.md` §6
  与 kc-asm 12:37 消息给出根因；lead 12:37 建 task-93 并令本侧只读复核。
- **根因（离线，kc-asm 定位 + 本侧独立对照核对）**：冻结探针仅做了每描述符 `c00/50` +
  `c00/20` 的绑定（`A@slot0` 未配 load、`C@slot2` 未配 store），随后直接 `a00`/`a20`。
  `a00/a20` 只是 SMEM 窗口 ↔ vreg 的 tile 搬运；stock DemoAdd / TileIR `t_add_f32_512`
  （112 words，words 0..54 prefix + body 55..67 + suffix 68..96；本模块默认 add 与 DemoAdd
  相同）在每个描述符绑定之后还有一整段 setup/config 并最终由 `f00`（load 发射）或
  `f10`（store 发射）触发：
  - A@slot0：bind 14/15 → cfg 16..33（`d20/01`、`d00/23`、`d60/02 b5l=1`、`d00/20`、
    `d00/21`、`702/01`、`502/00`(OP50)、`702/04`、`d20/00`、`d20/01`…）→ `f00@34`（low 0x1b010）；
  - B@slot2：bind 36/37 → cfg 38..48 → `f00@49`（low 0x10）；
  - C@slot4：bind 74/75 → cfg 76..94 → `f10@95`（low 0x1006）；
  - prefix 尾部 50 `d00/21` + sync 51 `d60/00 b5l=3`/52 `d60/02 b5l=3`/53 `d60/01 b5l=7`
    + 54 `d4c/06`；suffix 头部 68 `d4c/06`、尾部 96 `d00/21`、97 EXIT。
  冻结探针缺全部 cfg 与 `f00/f10` → A 窗口读 0（`out=0+1` 也只写 1，但 C 未回写 GMEM）、
  C 窗口从未被 `f10` store 到 GMEM → c 保持显式零初始化 → 与观测全零完全一致。
- **与 kc-asm 表述的细微差别（供 v2 复核）**：stock DemoAdd/`t_add_f32_512` 中**没有 `c00/30`**
  （`c00/30` 是其他内核里的 8B 描述符槽/参数装载，如 padFloat/CRRUint8/convSplitHW，读 8B 到
  sreg 对，不是 DemoAdd TMA setup 的必需项）；DemoAdd/TileIR 的 TMA setup 是 `c00/50`+
  `c00/20` 绑定 + cfg 块（含 `502/00` OP50）+ `f00`/`f10` 触发。另：stock 3-desc ABI 把
  **slot4 给 C 描述符**，与 P-L2a 的 `count u64@slot4` 冲突；P-L2a 前缀是 copyKernel（VMEM）
  15 字 prologue，不是 stock TMA prefix，且全核**无 suffix/d4c06 收尾段**（无 C cfg、无 f10）。
  v2 若保留 2 desc + count@slot4，必须给出与 stock 逐字一致的 A/C setup 来源；若改用 stock
  3-desc 布局，count 只能放 u32 槽 6/7/8（未验证）或另设计。
- **本侧动作（仅离线，不触设备/不改 kc-asm 冻结文件）**：
  - `tools/xmnpu_tileir_loopgen.py`：`TMA_LOOP_BLOCKERS` 两条更新（写明 FAIL 根因：缺
    per-desc cfg + f00/f10，a00/a20 仅窗口↔vreg 搬运；无 guard 契约/契约已 retired）；
    module docstring、TMA draft 段注释、`TmaLoopEmit.guard_contract()` 的 `pending_evidence`
    更新并新增 `root_cause_offline` / `stock_tma_setup_reference` 两字段；
    **`TMA_LOOP_VERIFIED=False`、`supports("tma_loop_v1")=False`、emit 默认仍抛
    `E_TMA_LOOP_UNVERIFIED`、`device_verified=False`/`guard_registered=False` 不变**。
  - 测试：`tools/test_xmnpu_tileir_loopgen.py` 仍 **479 PASS / 0 FAIL**（检查 len(blockers)==2 等）。
  - `notes/xmnpu-p2-loopgen.md` §5/§11 更新；`notes/xmnpu-p2-loopgen-design.md` §4.3 附注同上。
- **待办**：kc-asm 发 task-93 P-L2a v2 设计/词表 → 本侧只读逐指令复核（对照 stock DemoAdd/
  `t_add_f32_512` 的 A/B/C bind+cfg+f00/f10、slot 与 count 冲突、sync、负例、结构契约）→ 反馈
  kc-asm/lead/kc-guard2；之后按 lead 指示做 P2 下一项（reduce 任意 D / GEMM 生成）设计草稿。
  在 v2 真机 PASS + kc-guard2 注册新契约前，`tma_loop_v1` 始终 fail-closed、不放开 device_verified。
