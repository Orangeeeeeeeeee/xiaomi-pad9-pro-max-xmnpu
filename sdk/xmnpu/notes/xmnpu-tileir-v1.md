# xmnpu Tile IR v1（2D/stride、运行时标量参数、i8/u8/f16/f32 与图集成）

- 日期：2026-12-21
- 任务：task-48（P2：TileIR v1）；负责人 kc-elem
- 基线：task-45 Tile IR v0（`notes/xmnpu-tileir.md`，27 ELF 真机 23/23 + perf）
- 相关文件：
  - `tools/xmnpu_tileir.py`（v1 表达式 IR、校验、代码生成、numpy 解释器）
  - `tools/xmnpu_tileir_ops.py`（图编译器 `tile_pointwise` 节点适配：校验/参考/ELF/runner 参数）
  - `tools/test_xmnpu_tileir_ops.py`（本地 22 项 + 真机 15 项；`--emit-elf DIR`）
  - `tools/xmnpu_graph_compiler.py`（最小 hunk：import、采集、节点分支、解释分支、`--emit-elf`）
  - `artifacts/xmnpu/tileir/v1/`（15 个确定性 ELF + `manifest.json`）
  - `notes/xmnpu-tileir.md`（v0 设计/真机/perf，未改动）

## 1. 结论

- Tile IR v1 已实现并接入图编译器：新节点 `tile_pointwise` 把表达式 IR 编译成确定性
  `tile_<10hex>.elf`（prefix/suffix 复用 stock `DemoAddKernel` 模板，正文代码生成）。
- 支持：`f32/f16/u8/i8` 输入输出组合（load→CVT→ALU→CVT→store）、`compute=f32/f16/int`、
  2D 几何（`width≤512`、`rows`、`stride_a/b/c`）、运行时 f32 标量参数 `p6/p7`、
  常量折叠与强度化简、链式多节点（每个节点独立 kernel；同图无依赖的异构 kernel 合并进一个 ELF）。
- 验证：本地 `test_xmnpu_tileir_ops.py --local-only` **22/22 PASS**（14 正向 + 7 拒绝自检 +
  tileir selftest 通过）；真机 `--device-only` **15/15 bit-exact PASS**（GC.interpret 输出与设备输出
  逐字节一致，flock 持锁 + `timeout 20` + 单次执行，无异常/无重启）；本地 QA 见 §5。
- 旧 v0 路径未改：v0 函数无 v1 字段，`kernel_words` 走原分支；`artifacts/xmnpu/tileir/`
  27 个 v0 ELF 与 `manifest.json` 未变动；`tools/test_xmnpu_tileir.py` 仍全 PASS。

## 2. Tile IR v1 语义

### 2.1 表达式节点（`xmnpu_tileir` 构造器 → JSON dict）

| 构造器 | 语义 | 备注 |
|---|---|---|
| `c(v)` | f32 常量（int compute 时取整/掩码） | |
| `ld("a")` / `ld("b")` | 读输入 0 / 输入 1（2D 行带，TMA 窗口 0x0000/0x2000） | `ld("b")` 需要 `in` 第二个 buffer |
| `param(slot)` | 运行时标量参数（仅 slot 6/7，f32） | 节点字段 `p6`/`p7` 或 `params={"6":…}` |
| `add/sub/mul` | 二元 ALU | |
| `min_/max_` | 二元 min/max | `clamp` 展开为 max/min |
| `relu(a)` | `max(a,0)` | |
| `clamp(a,lo,hi)` | `min(max(a,lo),hi)` | int compute 仅 u8 |
| `neg(a)` / `abs_(a)` | 取负 / 绝对值 | |

支持 swizzle/交换（加法/乘法/min/max 可交换），左操作数可为叶子；不支持通用树重排，
具体见 `_validate_expr_v1` 报错。

### 2.2 图节点 `tile_pointwise`（GC → `xmnpu_tileir_ops`）

```
{"op":"tile_pointwise", "in":["a"] | ["a","b"], "out":"y",
 "in_dtype":"f32|f16|u8|i8", "out_dtype":"f32|f16|u8|i8",
 "compute":"f32|f16|int"（可省，见下）, "expr": {...},
 "width":W, "rows":R, "stride_a":…, "stride_b":…, "stride_c":…,
 "p6":…, "p7":…}
```

- `in`：1 或 2 个输入 buffer（`in[0]`=a、`in[1]`=b）；表达式只读 a 时只给 1 个。
  只有 `param`/常量的表达式也允许（仍给一个 dummy in）。
- 几何：`W=width ∈ [1,512]`、`R=rows`；`n` 可替代 `rows`（`rows=n//W`，要求整除）；
  `R ≤ 65535`（TMA u16 限制）；`stride_x ≥ width`（默认 = width），单位元素。
  元素偏移：buffer 行跨度 `stride`，处理 `R` 行 × 前 `W` 元素。
- 输入 buffer 需至少 `(R-1)*stride + 512*elem` 字节量级余量（TMA 窗口与 lane 尾地址），
  GC 默认 `max(4096, …)` 缓冲满足常见小用例；`stride<width` 报错。
- compute 推导：显式 `compute` 优先；否则 in/out 含 f32 → `f32`；f16 对 → `f16`；
  u8/i8 对 → `int`；无法推导（如 f32→u8）报 `cannot infer compute dtype`。
- 合法组合（校验见 `_validate_expr_v1` / `v1_config`）：
  - `compute=f32`：in ∈ {f32,f16,u8,i8}（u8/i8/f16 先 CVT 到 f32），out ∈ {f32,f16}；
  - `compute=f16`：in/out 仅 f16（不做 CVT，600 family）；
  - `compute=int`：in=out ∈ {u8,i8}（32 位 lane 语义，u8 零扩展、i8 符号扩展，最终截低 8 位）；
    u8 支持 min/max/clamp，i8 仅 add/sub/mul（min/max 未验证，校验拒绝）；int compute 不支持 `param`。
  - **不支持**：f32/f16→u8/i8、fp8（CVT 未验证）；f16 reduce v1（reduce 仍 v0）。
- 参数：`p6/p7` 为 32-bit f32 标量，经 ABI 参数槽 6/7（`KERNEL_ARG` 尾三 `u32` 中的前两个）
  传入；kernel 正文前有 `presave` 前缀（见 §3.2）。

### 2.3 校验与参考语义

- `xmnpu_tileir._validate_expr_v1`：检查 dtype 组合、允许 op、param 槽、树形状与重复读；
  错误类型 `TileIRError`。
- `xmnpu_tileir_ops.node_func`：节点字段校验 + 调 `pointwise(...)`（v1 函数带 `in_dtype/out_dtype/
  compute/params/width/rows/stride_*` 字段）。
- 参考：`xmnpu_tileir.interpret_rows` / `interpret_buffer` / `interpret_func`：
  numpy 逐行带（`stride` 行跨度、`fill=0x55` 填输出缓冲），f32/f16/int 运算顺序与 kernel 本体一致
  （f16 compute 按 f16 逐步舍入；int compute 32 位 wrap；CVT 用 numpy astype 的 RNE），
  与真机 15/15 逐字节一致。

## 3. 代码生成与 ELF 结构

### 3.1 模板与整体布局

- 函数 `kernel_words(func)`：`presave_words` + stock prefix `words[0:55]` + body + stock suffix
  `words[68:112]`；尾部 NOP 填充到 16-word/128B 对齐（`xmnpu_asm.kernel_def(..., align=128)`）。
- ABI：`make_abi(32, 16, 128, control_raw=0x2630, mode_raw=0x18)`（32 sreg、16 vreg、128B DSMEM 参数区）；
  INFO `(0,0,7)`；ARG 6 槽 `[0x300,0x302,0x304,0x206,0x207,0x208]`（3 个 TMA 描述符 + 3 个 `u32` 参数）。
- `presave_words(params)`（无参数时为空）：在 prefix 之前，把参数槽 6/7 的 `u32` 位模式
  搬进 vreg（`vec_binary(INT_ADD, src_a=slot, src_b=15(零 vreg), mode=0)`）并 `sync()`，
  再 `movi_s(6,0); movi_s(7,0); sync()` 清零 sreg（防后续误用）；与 stock unary/bcast 的
  param 预存形态一致（`notes/xmnpu-bcast.md`、kc-asm 复核）。
- 分支：prefix 的 `d4c` 分支（选 prefix/suffix 路径）与 suffix 相对分支随 body 平移，自检断言
  偏移后的两个字不变（`kernel_words` 内的 assert）；全部落在文本内。

### 3.2 body 结构（v1）

```
movi_v(v1, 0); RAMP_WORD(602/33)      # v0 = lane 字节偏移（f32: 4i, f16: 2i, u8/i8: i）
build_offsets()                        # v8=ramp+stride_a*a_off, v9=ramp+stride_b*b_off, v10=ramp|c_off(0x4000)
eval_expr(...)                         # 常量 movi_v；ld→a00(T=8/9 偏移 vreg, dst 新 vreg)+sync；ALU；CVT
[out f16] 744/0C f32→f16 + sync
sync()                                 # 写回前同步
movi_v(v11, 0); 602/14 v0 = v10 + v11  # 把 C 窗口偏移搬到 v0
a20 b4=out.b4, low=(out.b3<<24)|0x100000, reg=result, b5l=0   # T=0 store（stock 验证写法）
sync(0x01,0,0,7); sync(0x02,0,0,3)     # SYNC7 + SYNC3（与 stock DemoAdd 一致）
```

- 窗口与描述符：DSMEM 三个窗口 `0x0000=A`（desc arg0）、`0x2000=B`（desc arg1）、`0x4000=C`
  （desc arg2）；`a00` 的 `T=low[15:12]` 是偏移 vreg 索引（T=8/9 见 exactconv 真机证据），
  8/9 由 `build_offsets` 计算；`a20` 仅用 `T=0`（stock/dense/bcast 验证过的形态）。
- load：`a00` `b4=dtype.b4`、`low=(dtype.b3<<24)|(T<<12)|0x100000`（f32 b3=4, f16 b3=2, u8/i8 b3=1）；
  **每个 load 后 `sync()`**（b5l=1 形式，stock 模板）。
- ALU：
  - f32：602 family，`add=0x01, sub=0x01|0x400000, mul=0x00, min=0x02, max=0x03`（mode=1）；
  - f16：600 family 同 b4/低位（含 sub 的 bit22）；
  - int：602 family，`u8: add=0x14, sub=0x1a, mul=0x0e, min=0x02, max=0x03`；
    `i8: add=0x14, sub=0x1a, mul=0x0e`（min/max 未验证，校验拒绝）。
- CVT（实测表，见 `notes/xmnpu-dense-cvt.md`）：
  - `744/0C` f32→f16（RNE）；
  - `758/02` f16→f32，`758/08` u8→f32，`758/09` i8→f32；
  - CVT 后 `sync()`（stock 惯例）。
  - f32→s32（756/0C）已验证但 s32→i8/u8 未验证，故未开放 f32→i8/u8 输出。
- 常量：f32 常量 `movi_v(reg, bits)`；f16 常量先 f32 再 CVT 生成；int 常量取低 8 位/32 位；
  `clamp` 的 lo/hi 作为常量生成；i8 常量按 8 位 wrap，u8 按无符号。
- 常量折叠与强度化简：`c(a) op c(b)` 折叠；`x*1, x+0, min/max 同值` 等简化；
  `sub` 通过 negate-srcB 位实现，常量左侧自动交换（`_eval_expr_v1` 与 emitter 同规则）。

### 3.3 函数名 / ELF 名 / 确定性

- 函数名 `tile_<10hex>` 由函数 canonical 键（表达式 + 类型 + 几何 + 参数槽）哈希得出；
  ELF 文件名 `tile_<10hex>.elf`（`elf_name_for_funcs`），模块名 `<name>.mida`；同一图内
  多个函数（例如链式 2 个 dtype 不同节点）打进同一个 ELF，模块名取首函数名（c10 为
  `tile_fa062fe6a714.elf`，含 `tile_70d0c4c944` 与 `tile_7a0dff9cfb` 两个 kernel）。
- 内容确定性：相同 IR → 相同 bytes；`manifest.json` 记录 SHA-256/字节数/用例映射。

## 4. 图编译器集成（`tools/xmnpu_graph_compiler.py`）

- 导入：L49 `import xmnpu_tileir_ops as TO`（kc-asm 的 BCAST/POOL/LAYOUT import 行不动）。
- `compile_graph`：`tile_funcs = TO.collect_funcs(ir["nodes"])`（按节点 `tile_pointwise`
  的确定性函数去重），`tile_elf = TO.elf_name_for(tile_funcs)`；返回 dict 增 `tile_funcs/tile_elf`。
- 节点编译分支（在 `BCAST_OPS` 分支之后）：调用 `TO.node_node(nd, "n%d_%s", tile_elf)`，
  建立 out/a/b 缓冲（add_buf；out bytes=rows*stride_c，a/b 按输入已有缓冲或按 stride 建）、
  edges（a/b→out）、`nodes` 表项。TMA args：`desc0=A(或 dummy)、desc1=B(或 dummy)、desc2=C`，
  `P1={stride,R,1} P2={stride,R,1,1} P3={W,1,1,1}`，fmt f32=3/f16=2/u8=i8=1，
  3 个 `u32` 参数 = p6 bits, p7 bits, 0；`extra: block=512 dispatch=R traversal=0 shared=0x20000`。
- `interpret` 分支（BCAST 分支之后）：`TO.node_ref(nd, _getbuf)` → 输出缓冲 0x55 填充 + 行带写。
- `main --emit-elf DIR`：在写 elem/phase ELF 之后写 `TO.write_tile_elf(c, DIR)`（`tile_elf`）。
- 兼容：`tile_pointwise` 之外的路径不变；v0 TILE_OPS（`tile_add_f32` 等 18 个旧 op）仍走原分支。
- 当前 GC 状态（2026-12-21 16:57）：1770 行，md5 `a50be232b84232d339cbd90e1171d0b3`；
  与 kc-asm（task-39/44）改动无重叠（`BCAST_OPS` 行 90、分支行 881/1271；本任务行 49/572-573/905/1285/1756）。

## 5. 测试与真机证据

### 5.1 本地（`tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only`）

- 14 个正向用例：`GC.compile_graph` → `GC.interpret` 与独立 numpy 参考逐位比对 PASS；
  每例再经 `TO.write_tile_elf` 生成 ELF 并检查非空。
- 7 个拒绝用例（异常类型/消息关键字校验）：

| 用例 | 节点 | 期望错误 |
|---|---|---|
| f32_to_u8 | f32→u8（未给 compute） | `cannot infer compute dtype` |
| i8_clamp | i8 int + clamp | `clamp in int compute only supported for u8` |
| int_param | u8 int + param(6) | `int compute does not support runtime params` |
| b_without_2nd_in | 仅 1 个 in 且 ld("b") | `expr loads tensor 'b' but in has only 1 buffer(s)` |
| const_only | 只有常量 | `references no input tensor and no runtime param` |
| stride_lt_width | `stride_c=32 < width=64` | `width=64 must be <= stride_c=32` |
| rows_too_big | `rows=70000` | `exceeds TMA u16 limit 65535` |

- 另：`xmnpu_tileir.selftest()`、`xmnpu_tileir_ops` selftest 通过。

### 5.2 真机（`tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --device-only`）

流程：`GC.compile_graph` → `GC.interpret` 取期望；plan 写 `plan.xkg`、hex 输入写 `<name>.bin`
（缓冲大小补零）、`TO.write_tile_elf` 写 ELF；`adb push` 到
`/data/local/tmp/fsr4_npu/tileops/<case>/`；在设备上执行：

```
adb -s 192.168.233.158:5555 shell \
  'su -c "{ flock -x 0; cd /data/local/tmp/fsr4_npu/tileops/<case> && \
    LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 \
    timeout 20 /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run --plan plan.xkg \
    --elf-dir . --in-file a:a.bin … --out-file y:out_y.bin …; } \
    0< /data/local/tmp/fsr4_npu/.devlock"'
```

（持锁、单次、timeout 20s；成功判据输出含 `DeviceSync=0`；输出 `adb pull` 后与
`GC.interpret` 输出逐字节比较。）

15 个用例（全部 PASS）：

| 用例 | 说明 | dtype（in→out, compute） | W×R | 参数/特性 | ELF |
|---|---|---|---|---|---|
| c01_affine_clamp_f32 | `clamp(a*p6+1.5,0,6)` | f32→f32 f32 | 64×4 | p6=0.5 | tile_14688a7f55ad.elf |
| c02_affine_2in_f32_w100 | `clamp(a*p6+b*p7,-2,2)` | f32→f32 f32 | 100×3 | p6=0.25,p7=-0.5；W<512 | tile_7936500ff93b.elf |
| c03_f32_to_f16 | `clamp(a*0.5+1.5,0,6)` | f32→f16 f32 | 64×4 | 744/0C | tile_2e57e5a550da.elf |
| c04_f16_to_f32 | `a*1.5-0.25` | f16→f32 f32 | 64×4 | 758/02 | tile_0ba0348558a9.elf |
| c05_f16_compute | `clamp(a-0.25,-1,1)` | f16→f16 f16 | 64×4 | 600 family + sub bit22 | tile_2601eaa342c4.elf |
| c06_u8_int_affine | `a*3+7`（mod 256） | u8→u8 int | 32×4 | int ALU 0x0e/0x14 | tile_1eb4d72ee8bf.elf |
| c06b_u8_int_clamp | `clamp(a+20,10,200)` | u8→u8 int | 32×4 | int min/max 0x02/0x03 | tile_acec0ae4f874.elf |
| c07_i8_int_affine | `a*3-7`（wrap i8） | i8→i8 int | 32×4 | i8 符号扩展 | tile_c90295371312.elf |
| c08_u8_to_f16 | `clamp(a*0.5+2,-10,10)` | u8→f16 f32 | 64×2 | 758/08→ALUs→744/0C | tile_8f1991ec21a9.elf |
| c09_i8_to_f32 | `a*0.5-1` | i8→f32 f32 | 64×2 | 758/09 | tile_71ad3f04349f.elf |
| c10_chain_f32_f16_f32 | 2 节点链：f32→f16 clamp→`h*2+b`→f32 | f32→f16 / f16→f32 | 64×4 | 同图 2 kernel，输出 h+y | tile_fa062fe6a714.elf |
| c11_stride_2d | `a+1`，stride_a=stride_c=80 | f32→f32 f32 | 64×4 | 2D stride；行间隙 0x55 保持 | tile_ad98922745e8.elf |
| c12_param_only | `p6+1`（无 ld） | f32→f32 f32 | 64×2 | p6=3.25；dummy in | tile_c29d6f2ab92f.elf |
| c13_f16_relu_sub | `relu(a-b)` | f16→f16 f16 | 64×4 | 双输入 | tile_983d5ced2eed.elf |
| c14_f32_abs_neg | `abs(a)+(-a)` | f32→f32 f32 | 32×4 | neg/abs | tile_4b51c1b4cef1.elf |

真机执行结果：15/15 用例输出与 `GC.interpret` **逐字节相等**（4096B 缓冲），
`DeviceSync=0`，无超时/异常/重启。

### 5.3 回归

- `artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS**（total 35.5s，FAILS: []）。
- v0 回归：`tools/mlvenv/bin/python tools/test_xmnpu_tileir.py --local` → offline PASS
  （23 用例 + perf 离线）；`tools/mlvenv/bin/python tools/xmnpu_tileir.py selftest` OK；
  v0 代码路径/27 个 v0 ELF 未改动（真机 v0 23 例此前已 PASS，本任务不重复上机）。

## 6. ELF 清单（`artifacts/xmnpu/tileir/v1/`，15 个）

| ELF | bytes | md5 | sha256 | 用例 |
|---|---|---|---|---|
| tile_14688a7f55ad.elf | 2472 | e469c93d936368c576df919ea7048293 | 23243ea869660100f1ef4117dd0e79c27272e8db6c2d55cc838bf8d0dbfadb02 | c01 |
| tile_7936500ff93b.elf | 2472 | 377c41e03582e5e6d3ee17c7a0f141ed | e2fa6f9d48d93946fbb0308ef855c8a2a18a2013bbe46063a421a3992ca80e11 | c02 |
| tile_2e57e5a550da.elf | 2344 | 4e106452f6bbe647ef1c471e40802075 | 16c84c6aac20ef572d842daf6bcf4f7c8de23b6b35157b4948d79685722445d9 | c03 |
| tile_0ba0348558a9.elf | 2344 | e7a9252bc2a18a7e53471892be2680f2 | c18c7dde2d801f3973f881ae22bb14b58498055584e72e1f2ad8a56a50caa590 | c04 |
| tile_2601eaa342c4.elf | 2344 | 8b69da000819a7e888d34dd73358e633 | e909732ba0389670e27cc375e243f43bcb2d2ce2f3ee7ddc22548d604929d524 | c05 |
| tile_1eb4d72ee8bf.elf | 2344 | 76ca111fdd199fb0355af1d3f21fbf27 | f872408773f04d97741c5de71479bb9b4bb7df05cdad7dd8e0888b58da4136ad | c06 |
| tile_acec0ae4f874.elf | 2344 | e40dbf86e3e84b57e1d51d64444091ff | 1f64d1322bc0d83729fae3ee088ea6eff89daa0a8f921121ec46e8cec3131bf3 | c06b |
| tile_c90295371312.elf | 2344 | b186dabeb9c78f6cbe7c9581952624d4 | 72dea77910e4e42459c2433be53c52625869f2025ffd9974d57891526aa5302e | c07 |
| tile_8f1991ec21a9.elf | 2344 | 2f686cbe8405c6d138958053d158ded4 | 4f8decf47ae2c5256c043c9febb0b5a348c766dded7f3962761d4e9bb86700a5 | c08 |
| tile_71ad3f04349f.elf | 2344 | daf545002d560d8bdaa82900a3f441e9 | aba29bfe20ea865c1af2cfe5b30a8c4d31198a70ade2e51b4a20b02c23ff8895 | c09 |
| tile_fa062fe6a714.elf | 3928 | 3f9a98a15d7780f762c21ff79685c03a | 7574c8ad5bd02cb16b7e13368a1526791b0cab09df43170b5c979a37e5d5e4f6 | c10（2 funcs） |
| tile_ad98922745e8.elf | 2344 | d81404faa6b52077032fb7473ab6d6fb | 6abb58a4c4f5af1a3b5409154b13fecdfe715232f220f7c100ff235c928a14b2 | c11 |
| tile_c29d6f2ab92f.elf | 2344 | fbce1c93560a5cc7da3ca171e64dedfa | cbe86013b8f376525bf01b77c40b9586d136792af7895ba5506b675c26335b36 | c12 |
| tile_983d5ced2eed.elf | 2344 | 428141adbae6b61cd6ea206ff2fb1ba2 | 2d1f392ab2497a5a96796439e106a731299dcc394eb84c935c27571e4bb777eb | c13 |
| tile_4b51c1b4cef1.elf | 2344 | 25ce1bf341cfcee27ad1fa2b1f5aa4ba | 29bbd49ba7dce6c8fa52bd982a063db1b0ec9d156dad42856af48dc041f424eb | c14 |

- 重算：`tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-elf artifacts/xmnpu/tileir/v1`
  重新生成同时写 `manifest.json`；如改动函数名/宏/生成逻辑，SHA 会变，需重新登记白名单。
- 结构（`kernel_words` 元数据）：每个 kernel = presave（0 / 7=1 参数 / 9=2 参数）+ prefix 55 +
  body（16–33 words）+ suffix 44 words；末尾 NOP 对齐 16-word/128B。各用例 text words：
  c01 131（presave 7 + body 25）、c02 141（presave 9 + body 33）、c03 124、c04 120、c05 119、
  c06 119、c06b 121、c07 119、c08 126、c09 121、c10 两个 kernel 132+126（同 ELF 两函数）、
  c11 117、c12 122（presave 7 + body 16）、c13 120、c14 123。ELF 含头部/符号表，文件大小
  （2344/2472/3928B）不等于 words×8。
  每个 ELF 静态校验（`xmnpu_guard.validate_elf(strict=True, waiver=False)`）只有：
  2 类 policy ERROR（`ISA_SYNC_UNVERIFIED` 合计 146 处、`ISA_CTRL_UNVERIFIED` stock `d4c/06` 合计 32 处：
  单 kernel ELF `sync 8–10 / ctrl 2`，2 函数 ELF `tile_fa062fe6a714` 为 `(19,4)`）
  + 1 INFO `CFG_SEMANTICS_ASSUMPTION`；无 hard/CFG/ABI 错误。
  **注意（kc-guard 2026-12-21 纠正）**：这些 sync 并非全部来自 stock prefix/suffix——v1 body 也含
  `(b4=1,b5l=4)` TMA、`(b4=1,b5l=7)` SYNC7、`(b4=2,b5l=3)` SYNC3 等未验配方（stock prefix/suffix 同样
  含未验证变体）；`VERIFIED_SYNC` 只放行 canonical `(op=0xd60,b4=0x01,reg=0,low=0,b5l=1)`。
  登记白名单的依据是**精确 SHA-256 + 可复现性 + 真机 15/15 bit-exact 证据**，不是模板继承，
  也不把新 sync 形式加入 `VERIFIED_SYNC`。

## 7. kc-guard 白名单状态

- 2026-12-21 16:57 向 kc-guard 提交 15 个 ELF 的精确 SHA-256、生成命令、离线/真机证据与 findings；
  **2026-12-21 17:18 kc-guard 已复核并登记**（详见 `notes/xmnpu-guard.md` §9.14；§3.1 计数更新：
  `REVIEWED_P1_ELF_SHA256` 43、`BASELINE_ELF_SHA256` 224）：
  - 15 个 SHA/大小/manifest 全匹配；`--emit-elf` 重生成与仓库逐字节相同；`--local-only` 22/22 PASS；
  - 15 精确 SHA 已加入 `tools/xmnpu_guard.py::REVIEWED_P1_ELF_SHA256` 并自动并入 `BASELINE_ELF_SHA256`；
  - `xmnpu_preflight.py artifacts/xmnpu/tileir/v1 --allow-waiver --summary` → **PASS**
    `targets=15 waived=178`；无豁免（`--no-waiver`/默认）→ FAIL（`ISA_CTRL_UNVERIFIED` x32、
    `ISA_SYNC_UNVERIFIED` x146），属预期（豁免按 SHA-256 精确匹配）；
  - 当前状态：**已登记/已白名单**。
- 约束：若后续重新生成/改名/新增 v1 ELF 导致 SHA 变化，自动失去豁免，须按 `notes/xmnpu-guard.md`
  §9.5 重新提交复核（不自动继承）。
- 复现 preflight（已 PASS）：
  ```
  tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/tileir/v1 --allow-waiver --summary
  ```
- 结构/word 级证据见 `tools/xmnpu_tileir.py` 的 `kernel_words`、`xmnpu-kernels-tile` / `xmnpu-asm`
  笔记及 `notes/xmnpu-guard.md` §9.12/§9.14 的对齐说明。

## 8. 限制与未验证（后续任务候选）

1. **f32/f16→u8/i8 输出与 fp8**：未验证对应 CVT 编码（`756/0C` f32→s32 只做过 s32 中间测试），
   v1 校验显式拒绝；如需要可走 tile + stock_quant 组合路径。
2. **fp8**：v1 暂不支持；`xmnpu_fp8_quant` 图节点仍在。
3. **a00 T≠0 重载**：旧版实验发现 a00 读取的是 TMA/SMEM 窗口当前内容而非按 T 重载（A/B 窗口
   语义）；v1 未做同 kernel 多 tile 循环/重载，每节点一次 load；多 tile 由 TMA `dispatch=rows`
   与多节点/多行带完成（`rows` 上限 65535）。两半/多 pass 归约仍走 v0 或外部循环。
4. **v1 reduce**：未实现（reduce 继续用 v0 `reduce_fn`；v0 的 f16 累加策略/精度见
   `notes/xmnpu-tileir.md`、f16 累加待后续任务）。
5. **运行时参数**：仅 2 个 f32/u32 标量槽（p6/p7，`36B` 参数区经 presave 载入）；未接 xparam
   数组/va5 偏移向量（per-channel scale/shift、n/stride 运行时化待在 ABI 层扩展；
   `notes/xmnpu-asm-abi.md` 的 param 区块为 36B，v1 直接复用）。
6. **边界 predication**：不做 tail 掩码；`W` 可小于 512（TMA box=W 只搬运/写回 W 元素），
   但 lane 尾地址需落在缓冲/窗口内（依赖 GC buffer 4096 余量与 `stride≥width` 约束）。
7. **i8 min/max 未验证**（用 602/02/03 的 f32 语义不一定对 i8），校验拒绝；u8 min/max 已验证。
8. **f16 compute 常量/中间精度**：f16 常量经 f32→f16 CVT；f16 ALU 逐步舍入与 numpy astype
   结果在 15 例中一致（含 c05/c13），更多边界值待扩展用例验证。
9. **per-channel quant/两半 scale（stage3 grouped quant）**：待后续任务（需 xparam 数组 +
   逐 lane 偏移/scale 生成；当前 v1 仅标量参数）。

## 9. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
# 本地（22 项：14 正向 + 7 拒绝 + selftest）
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only
# 生成确定性 ELF + manifest
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-elf artifacts/xmnpu/tileir/v1
# 真机（15 项；自动持锁 /data/local/tmp/fsr4_npu/.devlock、timeout 20、runner xmnpu_kgraph_run）
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --device-only
# v1 模块自检
tools/mlvenv/bin/python tools/xmnpu_tileir.py --selftest
tools/mlvenv/bin/python tools/xmnpu_tileir_ops.py --selftest
# 本地 QA
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

## 10. 后续更新（task-56，2026-12-21）

- Tile IR v1 之后的扩展落在两份笔记：`notes/xmnpu-tileir-reduce.md`（`tile_reduce` v1：
  sum/max/min/mean、f32/f16 组合、2D stride、mean 乘 p6；本地 15 例+9 拒例、真机 15/15
  逐字节 PASS ×3 + 高频 80/80；14 ELF `artifacts/xmnpu/tileir/reduce/` 已入 guard §9.16
  白名单）与 `notes/xmnpu-tileir-v2.md`（`rowparam(index)` 按行参数数组 + f32→u8/i8 输出；
  本地 32/32、真机 21/21 PASS ×3；6 ELF `artifacts/xmnpu/tileir/v2/` 待 guard 白名单）。
- v1 工具链接口兼容：本节 §2–§8 的描述对 rowparam/u8/i8 输出扩展仍成立；数值运算次序
  仍为 f32 域（`756/0c` rint 仅在 u8/i8 输出时使用，配 f32 域 clamp）。
