# xmnpu Tile IR v0（P2「通用内核代码生成」起点）

> kc-elem，task-45（P2-TILEIR）。独立新文件：`tools/xmnpu_tileir.py`、`tools/test_xmnpu_tileir.py`、
> `notes/xmnpu-tileir.md`、`artifacts/xmnpu/tileir/`。未修改 P1/共享工具（graph compiler 等）。
> 真机 23/23 bit-exact PASS（16 逐点 + 7 归约）；性能与手写 `demo_add` 等价（112 words、~0.85–0.9ms）。

## 1. 目标与边界（v0）

Tile IR v0 是**一维 flat 逐点/归约**的最小可用程序表示与代码生成后端：

- 逐点：`y[i] = expr(a[i], b[i], const)`，支持 `add/sub/mul/min/max/relu/clamp/neg/abs` 的任意组合；
  f32 与 f16；任意元素数 n、任意行宽 W∈[1,512]（尾部零填充）、R=ceil(n/W)≤65535 行块。
- 归约：`out[r*512] = sum/max/min(x[r*512 .. r*512+511])`（2 的幂 9 级树形 fold；尾部用 identity 填充）；
  f32/f16；每行一个 output lane（lane 0），整 buffer 原地 in-place（A/B/C 三个描述符同一 buffer）。
- 代码生成：Tile IR → xmnpu 64-bit 指令字 → `.mida` ELF（复用 stock DemoAddKernel 前缀/后缀 112-word
  模板，生成 body 插在 words 55..67 位置）。ABI 与手工 `xmnpu_kernels_tile.py` 的 DemoAdd 变体完全一致：
  3 个 TMA 描述符参数（A/B/C，gid 0/1/2）+ 3 个 u32（0），`shared=0x20000, dispatch=R, block=512,
  traversal=0`，`--kernel <func.name>`。
- 不在 v0 范围（P2 后续）：u8/i8/fp8、循环（多 tile/行带循环、动态长度）、2D 分块/非连续 stride、
  逐元素广播向量/per-channel 参数、多输出、运行时标量参数（ka/kb/bias 作为 kernel 参数）——
  这些由后续 lowering 在 IR 上扩展（见 §7）。

## 2. IR 语法与 API

```python
import xmnpu_tileir as T

# 逐点：表达式构造器（不可变 dict）
f = T.pointwise("t_relu_f32", "f32", 333, T.relu(T.ld("a")), width=128)
f = T.pointwise("t_axpy_f16", "f16", 1024,
                T.add(T.mul(T.ld("a"), T.ld("b")), T.c(0.5)), width=512)
# 归约
r = T.reduce_fn("t_reduce_sum_f32_1024", "f32", "sum", 1024)

m = T.compile_func(f, out_dir="artifacts/xmnpu/tileir")   # 写 ELF，返回 meta
args = T.runner_args(m, in_a="a.bin", in_b="b.bin", out_c="c.bin")  # xmnpu_elf_run 参数串
ref = T.interpret_func(f, {"a": a, "b": b})["out"]        # 纯 Python 参考解释器
```

- 表达式节点：`{"op":"const","value":v}`、`{"op":"load","tensor":"a"|"b"}`、
  `{"op":"add|sub|mul|min|max","a":..,"b":..}`、`{"op":"relu","a":..}`、
  `{"op":"clamp","a":..,"lo":..,"hi":..}`、`{"op":"neg","a":..}`、`{"op":"abs","a":..}`。
  构造器：`c(v)`、`ld("a"|"b")`、`add/sub/mul/min_/max_(x,y)`、`relu(x)`、`clamp(x,lo,hi)`、
  `neg(x)`、`abs_(x)`。
- `TileFunc(name, kind, dtype, n, expr=None, reduce_kind=None, width=512, uses_a=True, uses_b=False, notes="")`；
  `TileFunc.validate()` 校验：dtype∈{f32,f16}、width∈[1,512]（reduce 必须 512）、R≤MAX_ROWS=65535、
  name∈[A-Za-z0-9_]+、const 有限、clamp lo≤hi；`to_dict()/from_dict()` 可序列化到 meta["func"]（meta 自包含）。
- 逐点 codegen 操作数限制（v0）：ALU 二元 op 的**右操作数必须是叶子**（load/const），不可交换 op 不满足则报错；
  `add/mul/min/max` 可交换会自动交换左右；`abs(x)` 仅支持叶子（max(x, -x)，需 x 为叶子）；`load b`（或纯常量）
  作为根时作为 copy 支持；`sub` 用 `602/01` 加 `0x400000` 位（源 B 取反）。`relu(x)=max(x,0)`、
  `clamp(x,lo,hi)=min(max(x,lo),hi)`（常量以 movi_v 装入临时 vreg）。中间值寄存器 v1/v2 轮转。

## 3. 后端流程（`kernel_words` / `compile_func`）

1. `stock_words()`：读 `artifacts/xmnpu/tile/elfs/demo_add_f32_add.elf` 的模板 kernel 112 words
   （`PREFIX_LEN=55`、`SUFFIX_START=68`；words 0..54 前缀、55..67 body、68..111 后缀）。
2. body 生成：`head = [movi_v(1, r1), RAMP_WORD]`（`r1` = 元素字节数移位 2/1；`RAMP_WORD` 为
   `602/33 low=0x1100 reg=0`，v0[lane] = lane << r1 = lane*elem 的字节偏移）+ `_PointwiseEmitter` /
   `_ReduceEmitter` 的 `em.w`。
3. `kernel_words` 自检：prefix 分支 word 12 与 suffix 相对分支 word 72/96 保持 stock 不变；总长 = 112+body 增量。
4. ELF：`A.kernel_def(name, text, sreg=32, vreg=3, arg=KERNEL_ARG, dsmem=0, abi=KERNEL_ABI,
   info=KERNEL_INFO, control_raw=0x2630, mode_raw=0x18, align=128)`；`KERNEL_ABI=make_abi(32,3,128,
   control_raw=0x2630, mode_raw=0x18)`、`KERNEL_INFO=make_info(7)`、`KERNEL_ARG=make_arg_raw(
   [0x0300,0x0302,0x0304,0x0206,0x0207,0x0208])`（与 `xmnpu_kernels_tile_demo_add` 逐字节一致）。
5. `meta` 键：`func,kernel,dtype,kind,W,R,dispatch,block,shared,traversal,tma_fmt,elem,element_bytes,
   buf_bytes,words,body_words,shift,sha256,kernel_words_sha256,elf_path,elf_sha256`。

### 3.1 逐点 emitter 要点

- `load_a(dst)`：`A.word(0xA00, 0x00, 0x04100000, reg=dst, b5l=0)`（a00，T=0→偏移 vreg v0，A 窗口 0x0000）。
- `load_b(dst)`：同上 `low=0x04102000`（T=2→偏移 vreg v2=0x2000+ramp，B 窗口 0x2000）。
- 载入延迟 sync：a00 后置 `pending_load`，下一次用到该寄存器（ALU/存储）前 `flush_loads()` 插
  `A.sync(0x01, 0, 0, 4)`；多个 load 合并为一次 sync4（与 stock DemoAdd 位置一致）。`a00`/`a20` 的
  b4/b3 由 dtype 决定（f32 b4=0x00,b3=4；f16 b4=0x50,b3=2），`0x04100000 | (b4<<... )` 具体见 `_Emitter.a00/a20`。
- `load_b()`（固定只进 v2）：`movi_v(2, 0x2000)` + `vec_binary(INT_ADD=0x14, reg=2, src_a=0, src_b=2, mode=1)`
  （v2=ramp+0x2000）→ `a20/a00` 编码 `low=(b3<<24)|0x102000`（T=2 选 v2，B 窗口 0x2000）reg=2。
- ALU：f32 用 `602` 族 `A.vec_binary(b4, reg=dest, src_a, src_b, mode=1)`（add=0x01、mul=0x00、
  min=0x02、max=0x03）；f16 用 `600` 族 `A.vec_binary_600`（同一组 b4 码 0x01/0x00/0x02/0x03）。
  `sub` = `0x01`（add）再 OR `0x400000`（取反源 B 的位），见 `ALU_OPS`。
- 常量：`const(reg, value)` 仅发 `A.movi_v(reg, bits)`（`702/02`，bits 为 f32 32 位/f16 16 位位模式），
  之后直接作为 ALU 的叶子操作数（vreg 常量广播到 512 lane）；不做 ramp 偏移。
- `relu(x)=max(x,0)`、`clamp(x,lo,hi)=min(max(x,lo),hi)`、`neg(x)=0-x`、`abs(x)=max(x,0-x)`（常量折叠：
  x 为常量时直接求值成一个常量）；实现见 `_emit_clamp_left/_emit_neg_left/_emit_bin`。
- 尾部不足 W 的元素：内核按完整行 W 处理（R*W 元素，TMA 描述符 W/R），输入补齐由 runner 的 buf 初始化与
  in-file 长度（n 个元素）零填充完成；测试只比较前 n 个输出元素（n 与 W 任意组合实测 bit-exact）。
- 存储：`flush_loads()` 后 `movi_v(2, 0x4000)`（结果在 v1 时；结果在 v2 时改用 v1）+ `vec_binary(INT_OR, reg=0,
  src_a=0, src_b=2, mode=1)`（v0 = ramp|0x4000）→ `a20`（`low=(b3<<24)|0x100000`，T=0 用 v0，reg=结果寄存器）
  → `A.sync(0x01,0,0,7)` → `A.sync(0x02,0,0,3)`。

### 3.2 归约 emitter（树形 fold + C 窗口重载）

`_ReduceEmitter.emit_reduce_body`（f32 sum/max/min；f16 sum/max）：

```
load_a(1); flush_loads()                        # v1 = 行 r 的 512 值（ramp 在 v0）
movi_v(2, 0x4000); vec_binary(INT_OR, reg=0, src_a=0, src_b=2, mode=1)   # v0 = ramp|0x4000（固定）
for shift in (1,2,4,8,16,32,64,128,256):        # 9 级（log2 512）
    a20(T=0, reg=1)                             # 把当前 512 值写到 C 窗口 0x4000+ramp
    sync(0x01,0,0,7)                            # 等 store
    movi_v(2, shift*elem); vec_binary(INT_ADD, reg=2, src_a=0, src_b=2, mode=1)  # v2 = v0 + shift*elem
    a00(low=0x04100000|(2<<12), reg=2)          # T=2，从 C 窗口按 v2 偏移读回（右移 shift 的 512 值）
    flush_loads()                               # sync4
    vec_binary(alu_op, reg=1, src_a=1, src_b=2, mode=1)   # v1 = v1 op v2
a20(T=0, reg=1); sync(0x01,0,0,7); sync(0x02,0,0,3)
```

- 每 kernel 单词数 171（与 R 无关，dispatch=R）；body words = 171-112+13 = 72。f16 用 600 族（add=0x01/max=0x03）。
- 行尾 identity 填充：测试/调用方把行内 >n 元素写 0.0（sum）/ -inf（max）/ +inf（min）。注意 f16 的
  `-inf` 位模式 `0xFC00`、`+inf` `0x7C00` 由调用方写输入；未做内核内自动填充。
- 输出：`out[r*512]`（lane 0），其余 lane 是中间 fold 结果（未定义，测试不比较）。`runner_args` 对 reduce
  使用 in-place `--buf X:n:in --in-file X:x.bin`，A/B/C 三描述符都指向同一 buffer（`--arg tma:X:fmt:0/1/2:...`），
  `--out-file X:c.bin`；调用方须把输入先按 rows*512 整理（尾部 identity）。

## 4. 关键硬件/语义发现（真机差分定位）

1. **a00/a20 是 SMEM 窗口 gather/scatter（不是直接 GMEM load/store）**：TMA 在 block 起始把描述符
   对应行载入 DSMEM；`a00` 读取 SMEM 窗口 ∋ `v[T]`（窗口 A=0x0000、B=0x2000、C=0x4000，T=low[15:12]
   为偏移寄存器索引），`a20` 写到 SMEM 窗口（C=0x4000），随后 TMA 写回 GMEM。**同核内 a20 写到 C 窗口后，
   后续 a00 读 C 窗口可见新值；读 A/B 窗口仍看到块起始 TMA 的原始数据**（GMEM 写回不会回流到 A 窗口）。
   最初 reduce 方案"store 后从 A 窗口重载"实测得到 `x0+x1+x2+x4+...`（错误结果 = 原行在不同 shift 累加），
   改为 store 到 C 窗口并从 C 窗口重载后 7/7 PASS。
2. 已证 sync 形式：`A.sync(0x01,0,0,b5l)`：`b5l=4`（a00 load 完成）、`b5l=7`（a20 store 完成/写回开始）、
   `b5l=1`（stock 模板前缀 word 19）；`A.sync(0x02,0,0,3)` 块尾/写回结束。参数化 sync 只验证了这些形态。
3. `602/14`（add 偏移）、`602/1a`（sub）、`602/31`（OR）在偏移/地址寄存器上逐 lane 正确；
   `602/33 low=0x1100` 生成 `lane << r1` ramp（r1=2 f32 / 1 f16）。
4. `movi_v(2, imm)`（702/02）后可直接用于 ALU/地址（`602/14` 把 ramp 与 0x2000/0x4000/常量相加）；
   f16 常量用其 16-bit 位模式。
5. `TMA p1={W,R,1}, p2={W,R,1,1}, p3={W,1,1,1}` 时 `dispatch=R` 每 block 处理一行；W<512 也正确
   （copy2d 的 TMA 支持任意行宽 ≤512；尾部元素由 TMA 边界按 W 截断，测试 n 与 W 组合均 bit-exact）。

## 5. 测试（`tools/test_xmnpu_tileir.py`）

```bash
tools/mlvenv/bin/python tools/xmnpu_tileir.py selftest            # 编码自检（与 stock DemoAdd 逐字对齐）
tools/mlvenv/bin/python tools/test_xmnpu_tileir.py --local        # 离线：解释器 vs numpy（23 用例）
tools/mlvenv/bin/python tools/test_xmnpu_tileir.py --device       # 离线 + 真机 23 用例（持锁/timeout 12）
tools/mlvenv/bin/python tools/test_xmnpu_tileir.py --device --only reduce
tools/mlvenv/bin/python tools/test_xmnpu_tileir.py --perf         # 与手写 demo_add 对比
```

- `--local`：selftest + 对每用例 `interpret_func == ref_pointwise`（f32 逐 bit；f16 以 f32 算后舍入）
  + reduce 与 numpy f64 相对误差检查（f32 tol 2e-5，f16 tol 5e-2）。**23/23 PASS**。
- `--device`：每用例 `compile_func` 写 `artifacts/xmnpu/tileir/<name>.elf`，push 到设备
  `/data/local/tmp/fsr4_npu/tile`，`flock -x /data/local/tmp/fsr4_npu/.devlock` 内 `timeout 12
  xmnpu_elf_run --elf ... --kernel <name> --buf A:n:zero --buf B:n:zero --buf C:n:out --in-file ...
  --arg tma:...`，拉回 `c.bin` 逐字节比较前 n 个元素（reduce 比较 lane0 位置）。**真机 23/23 PASS**
  （16 pointwise：f32 add/sub·mul/addc/relu/clamp/neg/abs/copyb/lrelu；f16 add/addc/relu/clamp/axpy/sub_ab；
  7 reduce：f32 sum(1024/512/1400)/max(2048)/min(512)、f16 sum(1024)/max(1536)），每 kernel launch
  ~0.8–1.5ms（含 runner 开销）。
- 失败安全：每次执行 `flock` 持锁、`timeout 12`，StreamSync/DeviceSync 非 0 或超时立即记录并停止后续
  （`--keep-going` 可继续）；本任务全程未出现异常/重启（DeviceSync=0）。
- 结果产物：`artifacts/xmnpu/tileir/*.elf`（23 用例 + 4 个 perf 内核，共 27 个）、
  `manifest.json`（每 ELF 的 name/words/dtype/W/R/sha256）、`perf.json`。

## 6. 性能/指令数对比（`--perf`，`artifacts/xmnpu/tileir/perf.json`）

| 用例 | tileir words | tileir ELF | tileir tail_avg | 手写 demo_add words | demo ELF | demo tail_avg | bit-exact |
|---|---:|---:|---:|---:|---:|---:|---|
| f16 add n=1024 (W=512,R=2) | 112 | 2240 B | 0.82 ms | 112 | 2600 B | 0.91 ms | 是 |
| f32 add n=512 (R=1) | 112 | 2232 B | 0.88 ms | 112 | 2600 B | 0.84 ms | 是 |
| f32 add n=1024 (W=512,R=2) | 112 | 2240 B | 0.89 ms | 112 | 2600 B | 0.90 ms | 是 |
| f32 reduce sum n=2048 (R=4) | 171 | 2792 B | 0.95 ms | 无手写等价内核 | — | — | 是（上文 7/7） |

- `add(a,b)` 的 tileir body 与 stock DemoAdd body **逐字相同**（selftest 断言 `words == stock`），
  因此 words/耗时与手写一致；tileir 的 ELF 更小（未携带额外数据）。
- tileir 优势：任意逐点组合（如 axpy/lrelu/多级 clamp）单内核完成（手写 demo 每个 op 一个 kernel、
  需多次 launch ~0.85ms/次）；reduce 无手写等价物，单次 launch 完成 512 元素树形归约（171 words）。
- 后续性能空间（P2）：R>1 时当前每 block 一行、单行 512 元素；更大 W/多行 tiling/循环可将
  1024 元素从 2 block 合为 1 block（当前 dispatch=R），或把常量/系数做成 kernel 标量参数避免重新编译。

## 7. 与 P1/P2 的关系与下一步

- 与 P1：`xmnpu_tileir` 是独立新模块；P1 的 `xmnpu_kernels_tile.py`/graph compiler 未改动。后续若把生成内核
  接入 graph compiler，可按 `meta` 直接产出 ELF + 节点 args（3 TMA 描述符 + 3 u32，`block=512, dispatch=R,
  shared=0x20000, traversal=0`），节点 `op` 用函数名。`runner_args` 已给出与 runner 完全一致的参数串。
- 与 P2 路线图：v0 已覆盖「逐点（add/mul/relu/clamp 等）+ 一维规约（sum/max/min）+ 任意元素数/尾部 +
  多 block TMA 调度 + 常量/广播标量」的最小闭环。后续扩展：
  1) 循环/动态长度与多 tile 循环（当前每 block 单行一次 load/store；stock unary 的多 tile 循环配方可参考）；
  2) 2D/任意 stride、行带切分、多 block 内循环（池化/GEMM 前置）；
  3) 数据类型扩展：i8/u8/fp8（dense/quant 模板已有 1B store 限制与 u8 ALU 配方）；
  4) 运行时标量参数（ka/kb/bias 从 sreg/arg 读入，避免为每个常量生成新 ELF）；
  5) 规约的 W>512 两侧（先行内 512 树形 fold，再跨行/跨块二阶段 reduce 与原子/多 pass 方案）；
  6) 与图编译器/CLI 集成（`tools/xmnpu_compile.py` 的算子 lowering 调用 Tile IR 生成内核）。
- guard/preflight：新 ELF 因**原样继承 stock 模板前缀/后缀**会报 2 类 policy finding：
  `ISA_CTRL_UNVERIFIED` d4c/06 @0x1b0 (x2，stock words 54/68) 与 `ISA_SYNC_UNVERIFIED` @0x98 (x27，
  word 19 `d600010200000000` = d60/02 b5l=1)，另有 `CFG_SEMANTICS_ASSUMPTION` INFO。
  **kc-guard 已按 SHA-256 将 27 个 ELF（23 测试 + 4 perf）登记进 `REVIEWED_P1_ELF_SHA256`**
  （`notes/xmnpu-guard.md` §9.12，逐条证据；manifest 见 `artifacts/xmnpu/tileir/manifest.json`），
  现在 27/27 在 `xmnpu_guard.validate_elf(strict=True, waiver=True)` 下 PASS（policy-only waived WARN）；
  新增/重写 ELF 需重新提交 kc-guard 复核 SHA。

## 8. 限制（v0 已知）

- 仅一维 flat；不支持 2D 张量/stride/转置（由 P1 layout ops 与后续 IR 扩展负责）。
- 一个 `TileFunc` 只生成一个 kernel；无循环、无动态 n（n 决定 R/dispatch，编译期常量）。
- 逐点右操作数须为叶子；不支持 `b` 与 `a` 的双非常量复合（可通过拆多内核/临时 buffer 解决）。
- f16 算术以 f16 ALU（600 族）执行；离线参考 `interpret_func` 按"f32 中间计算后每步舍入到 f16"建模，
  当前 16 个用例（含 axpy 链）真机逐 bit 一致；极端舍入边界仍需后续按硬件 600 族的舍入模式验证。
- reduce 的尾部 identity 需调用方填充；未做核内掩码/填充。
- 改动 kernel 生成逻辑会改变 ELF SHA-256：已登记的 27 个 ELF 不可覆盖（需重新提交 kc-guard 复核，见 §7 末）。
