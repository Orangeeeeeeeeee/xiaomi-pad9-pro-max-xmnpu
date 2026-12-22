# P2 TileIR loop / 多 tile 需求与接口草案（kc-ir，2026-12-22 02:45，离线讨论稿）

> 目的：给 P2（通用内核代码生成）定 lowering ↔ TileBackend ↔ TileIR 的最小接口，避免 P1 的
> "全 plan 级展开" 在大模型上继续膨胀节点数。本文是讨论稿，不改任何工具代码；与
> `notes/xmnpu-tileir-v2.md §8/§11/§12`（kc-elem）互补：那边是内核/模板现状与缺口，
> 这边从 lowering/图中立出接口与优先级。

## 1. 实测需求（P1 现状数据）

当前 P1 所有算子都靠 plan 级展开（copy2d/gather/convSplitHW/tile_* 节点串行链），代价直接
体现在真实模型的 plan 规模（真机 e2e 证据）：

| 模型 | plan 节点 | plan 大小 | kernels（节点数） | 真机事实 |
|---|---|---|---|---|
| mobilenetv2 | 11,380 | 6.86 MB | DemoAddKernel 9696 + convSplitHW 1583 + gather 98 | 旧 runner instantiate SIGSEGV（~7081 节点上限）；e2e 自动 split 3000 后 PASS |
| tinyyolov2 | 12,250 | 7.09 MB | DemoAddKernel 7762 + convSplitHW 1060 + gather 3428 | split=5 段 PASS（5 段 109s） |
| densenet121 | 8,042 | — | — | 需 split PASS |
| googlenet | 5,283 | — | LRN 288 elem + 24 fma + … | 需 split（首段 3000） |
| resnet18_v2 | 3,242 | 1.99 MB | — | PASS |
| squeezenet11 | 2,176 | — | — | PASS |

结论：
1. **节点数主要来自逐点/小算子**（DemoAdd 占 mobile 85%、tiny 63%）：每行 1 个 plan 节点，
   H*W/Cp 一上来就上万。
2. **convSplitHW 第 2 大来源**（mobile 1583、tiny 1060；convgen 分 OC/行带/微带）：
   生成式 Conv/DWConv/GEMM 的循环/分块能力是 P2 核心收益。
3. gather 第 3 大（tiny 3428；pool/layout 的 plan 展开）。
4. 节点上限 ~7,081（FSR4 fast 7081 OK / 7082 FAIL；不同 plan 资源占用略有差异），
   现在靠 e2e `--split-nodes 3000` 规避；分段=多次 LaunchGraphAsync+DeviceSync，损失融合与调度。

P2 目标（考核口径）：逐点/归约**无需手写**；GEMM/Transpose/通用 Conv 生成覆盖；性能 ≥
手写的 70–80%；-node 数/launch 数明显下降、不再依赖 3000 分段规避。

## 2. 需要的"内核内循环/多 tile"能力（分三档，风险递增）

### 档 A：ALU-only 计数循环（不重发 TMA）
- 用途：归约折叠（任意 D 的固定步骤循环替代 §11 的 9 阶段展开/多节点树）、寄存器/SMEM
  内多元素处理、fused epilogue 的小循环、逐点链中一次 load 后对多个 tile 的 ALU。
- 需求：`loop count` 为**编译期常量**；计数/比较/回边用已解码的 stock 标量循环骨架
  （`d20/01` 计数 + `d00` 标量 ALU + `d4c/02` 回边，kc-asm 解码清单），不引入动态
  runtime 上限/条件分支；loop 内只用已验证的 ALU/CVT/SMEM 配方与同步槽。
- 模板名建议：`counted_loop_v1` 扩展到允许 ALU（现有仅 copy/fill）；guard 结构化模板。

### 档 B：TMA-in-loop（循环内 load/store + 坐标更新）
- 用途：多行/多 tile 的流式处理（点式多行、GEMM K-loop、Conv 的 K/OC/spatial loop、
  宽行 tile loop、pool/gather 的 row band loop）；以及真正的双缓冲/流水。
- **未验证**（见 tileir-v2 §12.1）：循环体内重发/更新 TMA 描述符或坐标寄存器、
  loop-carried 同步约束、SMEM 窗口复用与 stale 语义、标量地址更新编码。
- 必须先由 kc-asm 解码 stock `concatFloat_TMA_thread`/`DequantQuant_f16_s8` 等循环体
  （`a00/a20` in loop + `d00` 地址流 + `d60` wait），产出新模板契约草案（建议
  `tma_loop_v1` / `tiled_loop_v1`），本地仿真 + 最小真机探针（1 block、2 行、循环 2 次
  load→ALU→store，持锁/timeout）通过后才允许生成器使用。

### 档 C：Predication / 动态边界（暂缓）
- lane 比较/选择（cmp/sel/cmov）、masked load/store、运行时循环次数（slot 6/7）。
- P2 初期**用静态技巧替代**：尾块用 TMA box 截断；**多行按编译期固定 `rows_per_block`**
  分节点，尾节点用更小的固定次数（如 rows=100 → 7 节点 × 16 行/block + 1 节点 × 4 行/
  block；每节点 dispatch=ceil(rows_i/rpb)）——不需要运行时 branch；不支持的余数组合
  退化为单行节点。等 predication 模板验证后再放开动态尾部。

## 3. 接口草案 A：Lowering ↔ TileBackend（图侧）

原则：P1 路径保持默认（不破坏现网 sha）；P2 后端作为**显式开关**接入，未支持 op 回退 P1
（可 strict 报 `E_TILE_UNSUPPORTED`）。生成的 ELF/节点仍走既有 legacy IR/plan 协议，runner 不变。

```python
# tools/xmnpu_tilegen.py（新增，P2；接口提案，名称可议）
@dataclass(frozen=True)
class TileOp:
    kind: str                    # "pointwise"|"reduce"|"softmax"|"instance_norm"|"lrn"
                                 # |"conv2d"|"gemm"|"pool"|"transpose"...
    inputs: tuple[str, ...]      # legacy buffer names（f16/f32/i8/f32 逻辑 NHWC）
    outputs: tuple[str, ...]
    attrs: dict                  # 规范化、可 JSON 序列化（见下）
    tiling: dict                 # TilePlanner 产出：tile_w/rows_per_block/oc_tile/k_tile/
                                 # bands/loop_mode("plan"|"kernel")/order
    precision: str = "f16"       # 累加/输出策略

@dataclass
class TileEmit:
    nodes: list[dict]            # 回填 legacy IR 的节点（可为生成 kernel 节点 + copy2d/subbuf 准备）
    subbufs: list[tuple]          # 需要声明的 subbuf 别名 (name, parent, off, size)
    elfs: dict[str, bytes]        # 生成 ELF（经 GC 的 include/ELF 机制落 plan）
    interpret: Callable | None    # GC.interpret 的 CPU 参考；None 表示要求外部注册
    diagnostics: list             # E_*/警告

class TileBackend(Protocol):
    def supports(self, kind: str, attrs: dict) -> bool: ...
    def compile(self, op: TileOp, ctx: "LowerCtx") -> TileEmit: ...
```

Lowering 接入：
- `Lowerer(..., tile_backend=None, tile_mode="off")`；`tile_mode ∈ {"off","plan","kernel"}`，
  或环境/CLI：`xmnpu_compile --tile-backend p2`（默认仍 P1）。
- 在 `_lower_*` 入口：若 `tile_backend and tile_backend.supports(kind, attrs)` 且策略允许，
  走 `_emit_tile(op)`，否则现有 P1 展开；tile 结果记录到 `stats["tile_kernels"]`，
  plan 发射/`interpret` 复用现有 GC 路径与 `TO`/`TO.collect_funcs`。
- 规范 attrs 示例：
  - pointwise：`{"layout":"NHWC","dtype":"f16","len":...,"shape":[N,H,W,Cp],"fused":["relu",...]}`
  - conv2d：`{"layout":"NHWC","dtype":"f16","N":1,"H":224,"W":224,"C":3,"Cp":16,
    "OC":64,"OCp":64,"KH":7,"KW":7,"stride":[2,2],"dilation":[1,1],"pads":[3,3,3,3],
    "group":1,"bias":true}`
  - gemm：`{"M":..., "N":..., "K":..., "transA":false,"transB":false,"bias":true,"dtype":"f16"}`
  - reduce/softmax/IN/LRN：显式轴/窗口/eps 等，禁止静默忽略属性（沿用 AGENTS §5）。
- `TilePlanner`：`plan(op, limits) -> tiling`；limits 由 arch 给出（TMA dims u16≤65535、
  box rows=1、block=512 lanes、dispatch≤65535、SMEM 窗口 128KB、共享预算、ELF 大小、
  节点预算）。放 kc-elem 的 tiler 或 `xmnpu_tilegen.py`，接口：
  `plan_tiling(kind: str, attrs: dict, limits: dict) -> dict`。

## 4. 接口草案 B：TileBackend ↔ TileIR（内核侧，提议给 kc-elem）

在现有 `xmnpu_tileir.py` 的表达式 DSL（`T.pointwise`/`T.reduce_fn` + `TO.node_nodes`）之上
需要的最小组件（先做档 A，再接档 B）：

```python
# TileProgram：一个生成内核的声明（与 plan 节点一一对应）
@dataclass
class TileProgram:
    name: str
    kind: str                  # "pointwise"|"reduce"|"conv"|"gemm"|...
    dtype: str                 # in/out/compute
    loops: list[LoopSpec]      # 循环嵌套（编译期常量、可 unroll）
    body: Callable | Expr      # 现有点式/归约表达式构造器；可访问 loop 归纳变量
    tiling: TileSpec           # 静态 TMA 描述符参数（tile W/R、subbuf offset、passthrough 等）
    guard_template: str        # "tile_loop_v1" 等，供 guard 结构化校验
    loops_mode: str            # "alu"（档 A）| "tma"（档 B，验证后再启用）

@dataclass(frozen=True)
class LoopSpec:
    var: str                   # 归纳变量名
    count: int                 # 编译期常量；运行时上限暂不支持
    step: int = 1
    unroll: int = 1
    kind: str = "serial"       # 预留 "parallel_tile"（块内多 tile）

def compile_tile_program(prog: TileProgram, *, out_dir=None,
                         write=True) -> dict:
    # 返回 {"func": TileFunc, "elf": bytes, "elf_name": ..., "sha256": ...,
    #       "program": meta, "interpret": callable}
```

需要 kc-elem 确认/补充：
1. `_build_body_*` 的发射器如何表达 `T.serial(n, body=lambda i: ...)` 和 loop-carried
   寄存器（A 窗口/SMEM 保留值）、循环内 sync 配方；canonical_func_key 必须包含
   loop count/unroll 以免同 key 不同体。
2. `TO.node_nodes` 目前把宽行拆成多 plan 节点（§9）；P2 需要"单节点 + 内核内循环"的
   路径，节点字段增加 `loop=` 元信息（或 pins 在 elf 内），plan.subbuf 仍由 GC 输出。
3. 多行/pipelining 的 TMA 描述符坐标更新需与 kc-asm 的模板绑定，不能先在生成器里猜。
4. interpret 参考：`interpret_rows`/`_v1_eval` 需支持归纳变量与循环；建议 CPU 参考复用
   现有表达式求值器，逐块模拟与 TMA box 截断规则一致。
5. 真机探针（lead 批准后）：
   - 档 A：`T.serial(2)` ALU-only（如 2 次 f32 affine 写回不同寄存器/槽），验证回边/计数。
   - 档 B：1 block、2 行、`T.serial(2)` 内 TMA load→ALU→store（最简流水，无 double buffer），
     校验 SMEM 窗口复用与 sync 顺序。均为单次、持锁、timeout，不批量试错。

## 5. 建议落地顺序（依赖/分工）

| 步骤 | 内容 | 负责 | 产出/验收 |
|---|---|---|---|
| P2.0 | 解码 stock 标量循环 + TMA-in-loop（`d00` 子操作、`d20/01`、`d4c/02`、`d02/06`、TMA 坐标） | kc-asm | 循环/坐标编码清单 + `tiled_loop_v1` 草案；本地仿真 |
| P2.0b | `counted_loop_v1` 扩到 ALU（或新 `alu_loop_v1`）；guard 结构化模板 | kc-guard/kc-asm | guard 负例（动态上限/非法回边拒绝） |
| P2.1 | TileIR `T.serial`/循环 DSL + canonical key + interpret；档 A 单节点离线 | kc-elem | `test_xmnpu_tileir_ops.py` 新增，visa ELF 清单 |
| P2.1b | 档 A 真机最小探针（ALU loop，1 block 或小图），持锁/timeout | kc-elem/lead | 真机 PASS 证据 |
| P2.2 | Lowering `TileBackend` 接口 + TilePlanner + `--tile-backend` 开关；pointwise/reduce 多行循环（多 planner 节点 + 尾部固定次数） | kc-ir/kc-elem | `tools/xmnpu_tilegen.py`、`xmnpu_lowering.py` hook；`test_xmnpu_lowering.py` 新用例；plan 节点数对比 |
| P2.3 | 档 B TMA-in-loop 探针（2 行 load→store）→ 宽行 tile loop / GEMM K-loop | kc-elem/kc-asm | 单节点真机 PASS，再进生成器 |
| P2.4 | 生成式 GEMM / 通用 Conv / DWConv / pool（loop over K/OC/spatial，边界/pad 由 TMA OOB/box 截断） | kc-asm/kc-elem/kc-ir | 覆盖 P1 的 convgen 路径；性能 ≥70% 手写 |
| P2.5 | 性能基准与收编：plan 节点/launch/ms 报告；perc → 手写差距；predication（档 C） | kc-model/lead | M2 Gate 数据；≥15 模型/生成算子覆盖 |

## 6. 风险与约束（必须写进各模板契约）

1. **未见验证前不生成**：档 B/C 的循环/TMA 坐标/predication 一律 fail-closed；生成器只产
   guard 已入册模板的结构，不产任意分支/回边。
2. **同步配方**：loop 内每次 TMA store 后重载需 `SYNC3`→`SYNC7`；循环间 A 窗口 stale 规则
   需逐模板验证；不可沿用单 tile 假设。
3. **边界**：TMA box 截断只对连续前缀安全；尾 tile lane 无效值不能进跨 lane 运算；
   多行尾部用节点分裂（编译期固定 rpb）而非运行时 branch；`dispatch=R` 精确匹配。
4. **精度**：f16 累加顺序/两步舍入与手写/参考对齐；GEMM/Conv 的 f32 累加策略要写清；
   quant 逐位一致按约定。
5. **plan 规模/分段**：生成循环后仍需 e2e 自动 split；报告新增 `nodes`/`segments`/`launch`
   指标，目标 15 模型 plan 节点显著下降（pointwise 节点数 ~0 手写展开）。
6. **guard/whitelist**：新模板（非逐 SHA）优先；生成 ELF 需 provenance/结构化校验，
   与 task-72 的白名单机制对接。
7. **旧模型不退化**：P2 默认关闭；开关打开后旧 P1 路径仍可回退；plan sha 变化列表由
   kc-model 重编/报告。

## 7. 待 kc-elem/lead 确认

1. TileBackend/TileProgram 命名与位置（新 `tools/xmnpu_tilegen.py` vs 并入 `xmnpu_tileir_ops.py`）；
   我倾向新文件 + 现有 GC 挂钩，便于我写 lowering 侧不改 kc-elem 文件。
2. 档 A 循环（ALU-only）是否可在不验证 TMA-in-loop 前先做并从 TileIR 侧提供最小 loop DSL；
   若 kc-asm 的 `counted_loop_v1` 只允许 copy/fill，需新模板名（`alu_loop_v1`）。
3. 多行策略：**编译期固定 `rows_per_block` + 尾部节点** 是否足够覆盖 P2.2（mobile/tiny 的
   DemoAdd 行数多为 H*W 整数，整除可切；余数走单行节点）？还是必须等动态 predication？
4. 谁先动：建议 kc-asm 做 P2.0 解码（不碰 P1 代码），kc-elem 做 P2.1 TileIR loop DSL 原型，
   我做 P0/P1 收尾后起草 `xmnpu_tilegen.py` 接口 + `lowering` hook（沙箱先出 patch 评审）。
5. 真机探针排期：档 A、档 B 各 1 次（持锁/timeout/最小规模），由 lead 放行后 kc-elem/kc-asm
   执行、记录证据到 notes；不批量试错。

## 8. 沙箱实现状态（P2.0/P2.1，2026-12-22 03:20，kc-ir）

**文件（仅新增，未改共享 tools）**：
- `tools/xmnpu_tilegen.py`（803 行，sha256 `7312fc3f4d526ef587211337c0aae9709915d72f14da10eab384a92abe060f17`，v0.1-sandbox）
- `tools/test_xmnpu_tilegen.py`（552 行，sha256 `fe40f3b97a6e78168ffba9176e52b1885e536deab43fb3a146998eaedd31414f`）

**API（当前）**：`TileGenError`；`LoopSpec(var,count,start,step,unroll,kind="serial",depth)`；
`TileBuilder.serial(count, body, var="i", step=1, unroll=1, start=0)`（编译期循环，`body(idx)`
按迭代序以 Python 常量调用；返回列表；嵌套记 `depth`；`kind` 暂 `"serial"`，与 kc-elem
对齐后改 `"counted"`）；
`TileProgram.pointwise(name, inputs, out, expr, dtype, in_dtype, out_dtype, compute, rows|n,
width, stride_a/b/c, params{6,7}, loops_mode="expand")` / `TileProgram.reduce(..., kind,
rows, p6/p7)` / `TileProgram.program(name, build, inputs, outputs, dtype)`；
`compile_tile_program(prog, loops_mode=None) -> TileEmit`；`interpret_tile(prog_or_emit, inputs)
-> {output: bytes}`；`plan_tiling(kind, rows=None, width=None)`；
`TileEmit(program, kind, loops_mode, nodes, loops, inputs, outputs, funcs, elf_name, elf_bytes,
elf_sha256, canonical_key, need_guard_review, guard_review_reason, diagnostics, notes)`，含
`.to_ir(input_specs)` 与 `.infer_input_specs(init)`，可直接交 `GC.compile_graph`/`GC.interpret`。
`loops_mode="alu_kernel"` 显式拒绝（`TileGenError`，提示等 kc-elem 的 `alu_loop_v1`/计数语义表）；
目前只实现 `"expand"`。函数/ELF 名/字节全部来自 `TO.collect_funcs/TO.elf_name_for/TO.elf_bytes`
单一来源，无独立 emitter。
Demos：`demo_add_f32`、`demo_relu_f16`、`demo_affine_f16`（p6/p7 + 可选 clamp，f32 compute）、
`demo_exp_f16`（两个 `ctx.serial` 循环共 14 节点）、`demo_reduce_mean_f32`。

**验证（真实运行）**：
- `tools/mlvenv/bin/python tools/xmnpu_tilegen.py --selftest` → `selftest OK (6 checks)`
- `tools/mlvenv/bin/python tools/test_xmnpu_tilegen.py` → **TOTAL 95 checks: PASS**
- add f32：`interpret_tile` == NumPy == 旧 GC `tile_add_f32`（逐位）；`to_ir → GC.compile_graph`
  `tile_elf == emit.elf_name`，`GC.interpret` 与 `interpret_tile` 逐位。
- exp f16（4096 elems + ±0/±18/±12/±19/±65504 边界）：14 节点（clamp 3 + Horner 6 + 平方 5）
  vs 旧 `_expand_tile_exp` 25 节点展开，**逐位一致**；两条 GC 路径一致；ELF magic/长度；
  节点列表、ELF 名、ELF 字节 sha256 重复编译确定性一致；`EXP_C == xmnpu_ops._EXP_C`。
- relu f16：除 -0.0 外逐位一致；**-0.0：旧 `tile_max_f16(-0,+0)` 保留 -0（0x8000），TileIR
  f16 relu 得 +0（0x0000）**，数值相等（契约差异，待与 kc-elem 决定测试/规格处理）。
- affine+clamp f16：与旧 `dense_f16_f32→fma_f32→tile_max_f32→tile_min_f32→dense_f32_f16`
  **逐位一致**（含无 clamp 变体）；p6/p7 字段落在节点上。
- reduce mean f32：与手工 `tile_reduce` 节点（GC interpret）逐位一致；sum close to float64。
- 编译期循环：count/start/step/unroll/var/depth 元数据；节点顺序与步长语义；嵌套顺序
  row-major；零次循环合法；显式 `expand` 可覆盖 program 的 `alu_kernel` 请求。
- 接口字段：`canonical_key` == 展开后普通 funcs 的 `T.canonical_func_key` 排序拼接（expand
  仅编译期重写，不产生新内核语义）；`elf_sha256` == ELF 字节 sha256；`expand` 模式
  `need_guard_review=False`（沿用 guard 既有 `tileir_pointwise_v1` 结构化模板策略，待
  kc-guard 确认；将来内核内循环/新模板 → True）。
- 诊断：未定义输入、重复输出、输入被覆盖、缺输出、空 build、未知 expr op、非法 reduce kind、
  expr 引用不在节点输入里的 tensor、>2 个 pointwise 输入、重复/非法 program 输入、
  `alu_kernel`/未知 loops_mode、plan_tiling rows/width 越界（>65535/非正）等均抛 `TileGenError`。

**已知契约/缺口（已与 kc-elem 对齐 2026-12-22 03:23）**：
1. relu -0.0 符号零差异：TileIR f16 relu 语义正式定为 `max(x, +0.0)`（-0.0→+0.0，与旧链路
   f16 `tile_max_f16(-0,+0)` 得 -0.0 符号位不同、数值相等）；测试含 -0.0 值相等断言并注明
   bitwise 不通；真机若测得相反以真机为准改 notes。exp/affine 在有限输入域逐位一致。
2. 真 BN/InstanceNorm 的逐通道 f16 输入 × f32 scale 超出 TileIR 单一 `in_dtype`；当前 demos
   用标量 p6/p7 affine+clamp 表达类 op 语义（`demo_affine_f16` 等价旧 fma 链）。P2 集成需
   mixed-dtype 输入、per-channel 向量输入或 rowparam 方案；kc-elem 确认：`T.rowparam` 仅
   per-row 标量（kW 个 f32/行），逐通道/向量缩放需 N>1 常量输入或新槽位，**暂列 P2 之后**
   （首期不写入接口必需项；demos 用 p6/p7 标量+clamp 可接受并标限制）。
3. 接口返回结构：`TileEmit` 已补 `canonical_key/elf_sha256/need_guard_review/guard_review_reason`；
   单节点 func 可从 `emit.funcs` 取（`TO.node_func(emit.nodes[0])`）。kc-elem 判据：
   `new_elf_sha not in guard.REVIEWED_P1_ELF_SHA256` 或模板/循环模式非既有
   `tma_pointwise_v1`/`tileir_pointwise_v1` 配方 → `need_guard_review=True`（每 ELF / 每节点，
   供 strict preflight/真机门控）。当前 expand 模式判 False（模板策略覆盖），待 kc-guard 确认。
   `canonical_key` 规则：expand 展开版必须与展开后普通 funcs 的 key 完全一致（已实现）；
   只有内核内循环（`kind="counted"`/`alu_loop_v1`）才把 count/start/step/unroll/var/depth/
   归纳用法 + 模板名纳入 key（B 档实现）。
4. `loops_mode="alu_kernel"` 待 kc-elem 探针/模板就绪；本沙箱不生成含回边 ELF。
5. 多行/节点数收益：expand 模式不减少 plan 节点；B 档（内核内循环/TMA-in-loop/静态多描述符）
   待 kc-elem 探针；当前只承诺 loops=[] 静态路径 + `TO.node_nodes` 列拆分。

**外部对齐**：
- kc-elem（03:19 评审）：同意命名/位置；档 A 新模板名 `alu_loop_v1`（不得复用 stock
  `counted_loop_v1`）；档 A 不减少 plan 节点，建议 P2.1b；B 档（TMA-in-loop/多 tile）是节点数
  主路径；多行 TMA box 已真机否定；首期承诺 loops=[] 静态 + `TO.node_nodes` 列拆分；B 档
  `LoopSpec.kind="counted"`、`unroll`、编译期常量 i、`row_offset/param_index` helper、
  loop-carried 显式槽、canonical key 含归纳变量形状；探针由 kc-elem 执行。
- kc-asm（03:19 task-74 设计，`/tmp` 沙箱未落盘）：保留 `fma_f32`/`scale_f32` 原 IR 字段，
  GC.compile_graph 对 len>4096 分流固定 TileIR ELF（`tile_pointwise_f32.elf` 两内核：affine
  `tile_6d9f40a85c` 与 scale `tile_ed0fe47577`），阈值与 `_fma32_par` 的 4096 一致，小 len
  保持 asm_param.elf；buffer 扩到 R*512*4、尾 lane 任意、前 L 输出逐位；影响 densenet121 3 个
  scale_f32（plan sha 变化，需 lead/kc-model 重跑）；Phase2 若把 `_fma32_par` 大 len 改回发
  `fma_f32` 会改 googlenet/inceptionv1/ultraface plan——需 lead 决策。我（kc-ir）确认现有
  IR 字段足够，不建议暴露独立 `tile_pointwise_f32` 原语。

**下一步**：等 lead 开工通知后做 P2 集成（Lowering `tile_backend` hook/`--tile-backend`
开关，默认路径 plan 完全不变；逐位对拍旧节点；性能基准与手写对比）；先出 hook 设计 patch
给 kc-elem/kc-guard/lead 评审。

## 9. 动态 ELF recipe 清单与 provenance（task-77，2026-12-22 05:20，kc-ir）

**背景**：kc-guard 为动态 `tile_<12hex>.elf` 定方案 B——recipe 清单 + builder 逐字节
重放（结构校验仍是 hard 门槛）：
- ELF 的 `.k_text/.k_abi/.k_arg/.k_info` 无几何字段；`n/width/rows/stride` 只进
  canonical key（→ kernel/ELF 名哈希）与 plan 的 TMA/dispatch。googlenet 25 funcs
  （全 v1 pointwise f16 relu）中 17 个 `n%512!=0`，densenet121 162 funcs 中 102 个尾行，
  width 全部 512 → 无法由 ELF 反推 `TileFunc`/名字。
- **顺序关键**：`A.build_elf` 按输入顺序输出 `.k_text.<name>` 段；生产 ELF 顺序 =
  `compiled["tile_funcs"]` dict 序（节点首次出现序），**不是** canonical key 排序。
  实测 googlenet：同序重放 == 原文件（sha256 `7bbb9027…`），按 canonical key 排序重放
  ≠ 原文件。recipe 的 `functions` 保存该写入序。

**实现**：
- 新模块 `tools/xmnpu_tileir_provenance.py`：
  - `build_tile_recipe(funcs, module_name="tileir.mida", elf_name=None,
    elf_sha256=None, elf_data=None) -> dict`（保序，不排序；校验唯一核名/ELF 名/重放字节）；
  - `write_tile_recipe_for_compiled(compiled, out_dir, data) -> dict`；
  - `tile_elf_provenance(path, strict=True) -> dict`：读 `<stem>.recipe.json` →
    校验 format/elf 名/sha256/functions schema（TileFunc 字段完整性+类型+`validate()`）→
    核名唯一 → `elf_name_for_funcs(funcs)==basename` → `elf_bytes_for_funcs(funcs,
    module_name=...)` 逐字节比对；`strict=True` 抛 `TileProvenanceError`（`.code`），
    `strict=False` 返回 `{"ok": False, "errors": [{"code", "message"}]}`；成功返回
    `{"ok": True, "elf", "elf_sha256", "recipe", "recipe_sha256", "module_sha256",
    "kernels", "canonical_keys", "functions", ...}`。
  - 错误码：`E_TILE_PROV_PATH/MISSING/JSON/FORMAT/SCHEMA/FUNC/DUP/NAME/SHA/REPLAY`。
- `tools/xmnpu_tileir_ops.py::write_tile_elf`：写完 ELF 后写
  `elfs/tile_<12hex>.recipe.json`（覆盖 compile.py、e2e materialize_elfs、bundle、
  GC `--emit-elf`）；recipe 写失败会删除半成品 ELF 并抛错。清单格式：
  `{"format":"xmnpu-tileir-recipe-v1","module_name":"tileir.mida","elf":"tile_<12hex>.elf",
  "elf_sha256":hex,"functions":[TileFunc.to_dict() 按写入序]}`。
- 测试：`tools/test_xmnpu_tilegen.py` 新增 `test_recipe_provenance`（正例重放、缺清单、
  坏格式/坏 sha/坏字段、函数重排（E_TILE_PROV_REPLAY）、函数篡改、重复核名、坏 JSON、
  写盘点拒绝错名/错字节且不留半成品），总计 190 checks PASS；`test_xmnpu_tileir_ops.py
  --local-only` 51/51、`test_xmnpu_compile.py` 28/28 通过。
- 约束：`elfs/` 中 `.recipe.json` 只供 host 侧 guard/provenance 读取；e2e staging 仅按
  plan token 推送 `.elf`，不会把清单推到设备。缺清单的旧 work_dir 会被 guard 拒绝（需重跑）。

## 10. 循环 IR v1（task-90，2026-12-22 11:35，kc-ir）

新增 `tools/xmnpu_tileir_loop.py`（schema `xmnpu-tileir-loop-v1`，当前仅模板
`tma_loop_v1` = 2 TMA 描述符 A@slot0 / C@slot2 + u64 count@slot4）+ `tools/test_xmnpu_tileir_loop.py`
（15/15 PASS，离线）+ `notes/xmnpu-p2-tileir-loop.md`（schema/错误码/API/guard 契约/评审结论）。
要点：
- 入口 API：`parse_loop`、`validate_loop`、`serialize_loop`、`loop_kernel_key`/`loop_kernel_name`/
  `loop_elf_name`、`loop_plan_args`、`loop_guard_contract`、`assert_generation_ready`、`example_loop`；
  纯函数、无 ELF/GC/设备依赖；loopgen（kc-elem）可直接 import。
- 字段冻结：`tiling{rows_per_block=1,width≤65535,box_width≤512,row_stride_bytes 4B 对齐, dtype∈f32/f16/u8/i8}`
  `loop{var,kind=counted,start=0,step=1,unroll=1,depth=0,count{argv_u64@slot4|compile_time}}`
  `body=[tma_load a, alu expr, tma_store c, advance...]`、`advance[{var,delta_bytes,per_iter:true}]`、
  `sync{prologue:[],per_iter:[load_wait,sync],epilogue:[sync7_sync3]}`、`predication{mode=none|external_nodes|tail_box}`、
  `sink{kind=epilogue,ops=[]}`；`rowparam` index 从 1 起；`params` 仅槽 6/7；`mask` 始终拒绝。
- fail-closed：`TMA_LOOP_V1_DEVICE_VERIFIED=False`、`TMA_LOOP_V1_GUARD_REGISTERED=False`（等
  kc-asm P-L2a 真机 PASS + kc-guard2 模板/白名单登记）；`loop_plan_args().generation_ready=false`
  且列 blockers；loopgen/GC 生成前必须 `assert_generation_ready`。`loop=` 与 `row_fallback` 同节点
  互斥、首版单循环无嵌套。与 kc-elem 设计评审结论见 `notes/xmnpu-p2-tileir-loop.md` §6。
- 本任务未改 GC / `xmnpu_tileir.py` / `xmnpu_tileir_ops.py` / `xmnpu_p2_tmaloop.py` / guard，P3
  冻结 plan sha 不变。
