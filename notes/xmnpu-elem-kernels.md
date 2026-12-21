# xmnpu 逐元素（f32 affine/激活）内核与 i8 残差加/重定量图组合

状态：**真机 18/18 bit-exact PASS**（`tools/test_xmnpu_elem.py --verify`，2026-12-18）。
产物：
- `tools/xmnpu_kernels_elem.py`：`ElemAffineF32Kernel_<8hex>` / `ElemMulF32Kernel_<8hex>` 自研 512-lane dense f32 内核生成器 + union ELF。
- `artifacts/xmnpu/kernels/elem.elf`（5 个 canonical 配置内核，8968 B，md5 `1b531a9c262023c8ed7d2da08d7ee6b0`）。
- `tools/xmnpu_elem_ops.py`：独立 plan/IR 组装 + 独立 CPU 解释器（不依赖/不修改 `xmnpu_graph_compiler.py`）。
- `tools/test_xmnpu_elem.py`：独立 numpy bit-exact 对拍；`--selftest`（CPU）、`--verify`（真机）、`--only NAME`、`--local-only`。

## 1. 内核 ABI 与模板

复用 `artifacts/xmnpu/kernels/dense_cvt.elf` 的 stock 模板/ABI（`xmnpu_kernels_dense.py` 的 `DEMO_ADD_STOCK_WORDS`）：
- ABI：`make_abi(32,16,128,control_raw=0x2630,mode_raw=0x18)`；INFO = `struct.pack("<III",0,0,7)`；ARG = `make_arg_raw([0x300,0x302,0x304,0x206,0x207,0x208])`（3 个 TMA 描述符 fmt=3/gid 0,1,2 + 3 个 u32=0）。
- 参数：3 个 TMA 描述符（A=in0、B=in1/常量向量、C=out）、len 由 host 侧几何给出：`block=512, dispatch=R=ceil(len/512), traversal=0, shared=0x20000`；每个 buffer 实际大小 `R*512*4` 字节（512-lane 整行；尾部元素由 host 零填充）。
- 模板 word 布局（stock 55..68）：55 `movi_v(1,2)`；56 `0x602/33` ramp；57 `a00` load A→v1 T=0；58 `movi_v(2,0x2000)`；59 `0x602/14`（int/addr add）v2=v0+v2；60 `a00` load B→v2 T=2；61 `SYNC_TMA`；[body]；63 `movi_v(2,0x4000)`；64 `0x602/31`（OR/copy）v0|=0x4000；65 `a20` store C←v1 T=0；66 `SYNC7`；67 `SYNC3`；68 模板后缀 `d4c/06`（若 body 变长可安全平移，仅 NOP 截断）。
- 实际 5 个 canonical 内核（常量编译期烘焙进 `movi_v` 立即数，一个组合一个内核名字/ELF 条目）：
  - `ElemAffineF32Kernel_87a89379`：relu（ka=1,kb=0,bias=0,lo=0,hi=+inf）
  - `ElemAffineF32Kernel_d6a2458e`：identity（同上去 clamp）
  - `ElemAffineF32Kernel_220bdbeb`：add（ka=kb=1,bias=0,lo=-inf,hi=+inf）
  - `ElemAffineF32Kernel_95dca149`：relu6/clamp（ka=1,lo=0,hi=6）
  - `ElemMulF32Kernel_c8ca7392`：mul（bias=0,lo=-inf,hi=+inf）— 用于 per-channel scale 后乘
  - 其它 (ka,kb,bias,lo,hi) 组合由 `build_elf_bytes(cfgs)`/`write_elf(path, cfgs)` 按需生成；`cfg_key(cfg)`/`kernel_name(cfg)`/`cfg_from_name(name)` 给出与节点名一致的映射（`ElemAffineF32Kernel_<md5(json(cfg))[:8]>` / `ElemMulF32Kernel_<md5(json(cfg))[:8]>`，`norm_cfg(..., mode="mul")`）；`register_cfg(cfg)` 可把配置加入全局注册表；测试侧用 `elem_ops.elem_configs(ir)` 汇总某 IR 所需配置。
- 指令配方（全部为已知安全指令；**无任一 1B store**，输出 f32 稠密）：
  - prefix：`movi_v(1,2)` → `ramp` (602/33) → `a00 T=0` 载 A 到 v1 → `movi_v(2,0x2000)` → `602/14 v2=v0+v2` → `a00 T=2` 载 B 到 v2 → `SYNC_TMA`；若 body 前有 `movi_v`，`SYNC_TMA` 后先留 4 拍 SYNC 再算。
  - affine body（30 words）：`movi_v(3..7)=ka,kb,bias,lo,hi`；每步 `SYNC` 后 `602/00 v1=v1*v3`；`602/00 v2=v2*v4`；`602/01 v1=v1+v2`；`602/01 v1=v1+v5`；`602/03 v1=max(v1,v6)`；`602/02 v1=min(v1,v7)`。运算次序与参考严格一致：`y = min(max((a*ka + b*kb) + bias, lo), hi)`（每步独立 f32 舍入，无 FMA 融合）。
  - mul body（24 words）：`movi_v(3..5)=bias,lo,hi`；`602/00 v1=v1*v2`（a*b）；`602/01 v1=v1+v3`（+bias）；`602/03 max(v1,v4)`；`602/02 min(v1,v5)`。
  - 模板寄存器约束（踩坑记录）：v0 是 ramp 基址寄存器（0..511 步进）、v1=A、v2=B，不可当临时寄存器；`SYNC_TMA` 后首个 `movi_v` 不可写 v0；`SYNC_TMA` 后立即 `a00` 会读到旧数据（必须隔 4 拍或先做 `movi_v`）；杜绝 cvt（0x758）与低 half 非零的 `vreg_b` 形式（会写坏 v0/v1）；`movi_v` 写入的是 vreg 常驻标量（对 512 lane 广播），不是 sreg。
  - 窗口/加载：TMA 是 512×f32 = 2KB 行窗口；dense f32 的 TMA 载荷 = 512 连续元素整行，不会自动 widen；`SYNC` 0xd60/1 + b5l=4 (TMA) / b5l=7、3 (store)。

## 2. 图级组合（`tools/xmnpu_elem_ops.py`）

- IR（dict）：`{"inputs": {buf_name: nbytes}, "nodes": [...], "outputs": [buf_name]}`。
  - `elem_affine_f32` 节点字段：`op`, `a`（输入 buf 名，或 `in:[...]`）, 可选 `b`（缺省=全零自动补 `out+"__zb"`）, `out`, `len`（逻辑元素数，实际补到 `R*512`, `R=ceil(len/512)`）, `ka`,`kb`,`bias`,`lo`,`hi`（per-tensor f32 常量）。
  - `elem_mul_f32` 节点字段：`op`, `a`, `b`, `out`, `len`, `bias`,`lo`,`hi`。
  - `dense_s8_f32` 节点（复用 `xmnpu_dense.py` 的解析）：`{"op":"dense_s8_f32","in":["a"],"out":"af","len":n}`（可选 `"elf"`，默认 `dense_cvt.elf`）。
  - `stock_quant_f32_i8` 节点：`{"op":"stock_quant_f32_i8","input":"y","out":"q","W":W,"R":R,"scale":..,"zp":..}`（可选 `shared`、`traversal`、`elf`；要求 `W<=1024` 且 `W*R*4 == input buffer size`）。
- `compile_graph(ir)` 返回 compiled dict：`{"bufs": OrderedDict(name -> {size, init}), "nodes", "edges", "plan": str, "outputs", "elem_configs"}`。
  - `plan` 文本格式（与 `xmnpu_kgraph_run --plan` + graph compiler/quant_ops 一致）：`buf <name> <nbytes> <in|out|zero|hex:...>`；`node <id> <elf> <kernel> <args...> <extra>`；`edge <src_node> <dst_node>`。hex 初始化（scale/zp 常量缓冲）的 buffer 在 plan 中写作 `in`，由测试侧 `emit_in_files` 按名字写 `<name>.bin` 并通过 `--in-file <name>:<name>.bin` 提供；普通输入也写作 `in`，由 `--in-file` 提供。
  - 每个 elem 节点 args 依次为 `arg=tma:<buf>:3:<gid>:512,1,1:512,<R>,1,1:512,1,1,1` ×3（A,B,C gid=0,1,2），再 3 个 `arg=u32:0`；extra：`block=512 dispatch=<R> traversal=0 shared=0x20000`（`elem_args`/`elem_tma_extra`/`elem_extra`）。
  - dense 节点 args/extra 由 `xmnpu_dense.dense_args`/`dense_extra` 给出；quant 节点 9 个 TMA/几何/scalar 参数与 `stock_quant_*` 一致（`xmnpu_quant_stock_ops.py`）。
  - 中间 buffer 自动加入；buffer 大小以元素字节数为准（quant/stock 约束而非 4KB 最小；48 字节的 scale/zp 常量块也可用 hex 初始化）。
- 独立解释器 `interpret(ir, compiled, feed=None)`：纯 numpy float32 逐步建模上述运算与 stock quant 参考公式（`elem_ref`），返回各 buffer 字节；`python tools/xmnpu_elem_ops.py --selftest` 可独立跑。测试侧 `test_xmnpu_elem.py` 另有不复用 `interpret` 的独立参考（防参考退化），并对 `interpret(ir, compiled, feed)` 结果与 expected 做断言。
- i8 残差加+ReLU+重定量（per-tensor）标准链（4 节点）：
  1. `dense_s8_f32`(a) → f32 `ya`
  2. `dense_s8_f32`(b) → f32 `yb`
  3. `elem_affine_f32`(`a=ya`,`b=yb`, `ka=sa`, `kb=sb`, `bias=0`, `lo=0`, `hi=+inf`) → f32 `y`
  4. `stock_quant_f32_i8`(`scale=sout`, `zp=0`) → i8 `q`
  参考公式与实现 bit-exact：`q = clip(rint_f32(y * (1.0f/f32(sout))) + zp, -128, 127)`，其中 `y = f32(f32(f32(a)*sa) + f32(b)*sb)`，`1.0f/sout` 用 f32 倒数（与 `quant_ref` / stock quant 内核一致：`inv = np.float32(1)/np.float32(scale)`，`x*inv` 后 RNE，再加 zp 截断；f32 输入时 scale 不做窄化）。
  - 仅 ReLU：`dense_s8_f32 → elem_affine_f32(ka=1, lo=0, hi=+inf) → stock_quant_f32_i8(scale=1.0, zp=0)` ⇒ 精确 `max(0,x)`（scale=1 时 `inv=1.0f`，乘法不改位）。
  - 单输入 re-quant：`dense_s8_f32 → elem_affine_f32(ka=1, 无 clamp) → stock_quant_f32_i8(scale=sout, zp=0)`。
  - `stock_quant_f32_i8` 约束：9 参 stock 内核，per-tensor 标量 scale/zp，`W ≤ 1024` 且 `W*R == len`；本测试 C=16/32/64 时取 `W=C`、`R=len/C`（R=64/128/256/960/2560/9600 均验证）。注意 W/R 在 per-tensor 语义下只是几何切分，不要求 W=C。
- 重要 plan 事实（复现用）：
  - dense 节点：`dense_s8_f32` `elf=dense_cvt.elf`，kernel `DenseS8ToF32Kernel`，`block=512, dispatch=ceil(len/512)`；
  - stock quant 节点：`kernel=Quant_Infloat_Scalefloat_Outint8_t_Gen`，`elf=quant.elf`（`artifacts/xmnpu/quantraw/quant.elf`；设备上 `xmnpu_kgraph_run` 以 `--elf-dir ..` 相对目录找 ELF，所以放到 `DEV_DIR/elem.elf`、`DEV_DIR/dense_cvt.elf`、`DEV_DIR/quant.elf`）。

## 3. 真机验证（18/18 PASS，bit-exact）

测试环境/命令：`tools/mlvenv/bin/python tools/test_xmnpu_elem.py --selftest`（CPU，全 18 用例）；`tools/mlvenv/bin/python tools/test_xmnpu_elem.py --verify`（真机）。
设备约定：`ADB=/usr/bin/adb`（PATH 中），`SERIAL` 默认 `192.168.233.158:5555`；设备工作目录 `/data/local/tmp/fsr4_npu/xmnpu/elemtest`（可用 `ELEM_DEV_DIR` 覆盖）；运行命令：
`adb -s $SERIAL shell "su -c '{ flock -x 0; cd $DEV_DIR && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 timeout 20 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. <args>; } 0< /data/local/tmp/fsr4_npu/.devlock'"`（与 kc-conv/kc-asm 串行；runner 从 `tools/npu/out/xmnpu_kgraph_run` push）。
用例与结果（`--verify` 末尾 `RESULT 18/18`）：
- f32 内核：`k_f32_R1`(512) / `k_f32_R8`(4096) / `k_f32_inf_autoB`(b 缺省=0 自动补零, 1024) / `k_f32_tail1000`(1000 尾补 24) / `k_f32_mul`(4096) — PASS。
- i8 链：`i8_relu_W16_R256`（relu+requant 0.0625） / `i8_relu_scale1_W16_R256`（ReLU 保持数值） / `i8_requant_W32_R128`（0.37→0.73） / `i8_resadd_relu_W16_R256`（64x40 C=16 ⇒ R=2560） / `i8_resadd_bias_zp_W16_R256`（zp=-12） / `i8_resadd_relu_64x40_C16`（len=40960） / `i8_resadd_relu_W32_R960`（len=30720） / `i8_resadd_relu_64x40_C32`（len=81920） / `i8_resadd_relu_C16_R9600`（len=153600，R=9600 大 R） — PASS。
- per-channel 两半原型：`pc_twohalf_C16_R64` / `pc_twohalf_C16_R2560` / `pc_twohalf_C32_R960` / `pc_twohalf_C64_R960` — PASS。
每用例所有 output buffer 字节级与独立 numpy 参考比较，报告 `PASS` 并带 buffer 大小。

## 4. per-channel / 两半 scale 评估与原型

- 现状限制：stock `Quant_*_Gen` 只支持 per-tensor 标量 scale/zp（9 参 ABI），不支持 per-channel scale/zp；tile 内 1B 稠密 store 仍未解，故 i8 输出仍走 stock quant。
- 选定可行方案（已实现原型，真机 PASS）：把 per-channel scale 折成 **f32 逐 lane 乘法**，而非拆半/多次 quant：
  1. 预构建 512-lane 常量缓冲 `mvec`（f32）：lane j 对应的真实元素位置 `idx = r*512 + j`（r 为 tile 行），输出通道 `c = idx % C`，`mvec[r*512+j] = f32(1.0f) / f32(scale[c])`。FSR4 假设 channel-last（`i % C` 即通道）。
  2. `elem_mul_f32(a=y, b=mvec, bias=0, lo=-inf, hi=+inf)` 得 `y2 = f32(y * m_c)`；
  3. `stock_quant_f32_i8(scale=1.0, zp=0)` ⇒ `RNE(y2 * 1.0f)` = `RNE(y * inv_c)`，**与"per-channel stock quant"公式逐位一致**（scale=1 时内核 `inv=1.0f/1.0f=1.0f`，乘以 1 不改变 f32 位；RNE 在 f32→i32 进行）。zp per-channel 时可再加一步 `elem_affine_f32(a=y2, b=zp_vec, ka=1,kb=1)` 再 quant(scale=1,zp=0)，因为 RNE(x+n)=RNE(x)+n（对整数 n 且 |x+n|<2^23 成立，需注意极端值）。
  4. 通道布局条件：常量向量周期 `C | 512`（C=16/32/64/128 等）时每行同一 512 向量；`C ∤ 512` 时直接按 `(r*512+j)%C` 构建 R×512 的不同行即可（内核按行 TMA 读，不要求周期），故任意 C≤1024 均可。前置/后置 stock quant 的 W/R 选择只是几何参数（per-tensor），不要求 W=C。
  5. 代价：i8 残差+ReLU+重定量 + per-channel scale 共 5 节点（dense×2 + elem_affine + elem_mul + stock_quant），比 per-tensor 多 1 个 elem_mul 节点（1 次 512-lane pass）。语义精确，不需要按半行拆分/gather/concat。
- 评估过的替代方案（不采用）：
  - *拆半 + 两次 stock quant*：C=16 时半通道=8 元素/行不构成整 512-lane 行，需要按通道 gather/stride 拆半行（或 1B TMA/专用 reshape），代价高且 stock quant 仍需先有按 half 排布的张量；而 f32→i8 的 per-channel 语义可直接用上述 mul+scale=1 达成，故不拆。
  - *把 m_c 折进残差系数（ka/kb 乘 inv_c）*：会改变 f32 运算次序（`(a*sa+b*sb)*inv_c` vs `a*(sa*inv_c)+b*(sb*inv_c)`），与 `RNE(f32(y)*inv_c)` 不保证 bit-exact，且每个通道需不同内核常量，不可行。
  - *自研 f32→i8 稠密内核*：1B store 问题未解（stock quant 现成且已验证），不为 quant 重复造轮子。
- 仍存在的限制：
  - per-tensor 常量（ka/kb/bias/lo/hi）在编译期烘焙到内核立即数：每种常量组合生成一个新内核名/ELF 条目（union ELF 21KB 级别，100 个内核仍可接受但应去重缓存）；不支持运行时标量参数（若要运行时参数需另做 param-ABI 内核；本任务固定权重/scale 场景编译期常量已够用）。
  - 只有 2 个输入（a,b）；3 输入以上需多 pass 组合；mul 模式仅 `y=a*b+bias`（无 b 缓冲乘法之外的东西）。per-channel bias/zp 的现成路径：`elem_affine_f32` 的 `b` 是逐 lane 缓冲，`ka=1, kb=1` 时 `y=a+b_vec`（f32 加法），随后 `stock_quant(scale=1.0, zp=0)` 得 `RNE(a_zp)`，对整数 zp 满足 `RNE(x+n)=RNE(x)+n`（|x+n|<2^23 时精确）。
  - 尾部不足 512 元素按 0 输入计算并量化（结果落在 padded 区，忽略即可；若输入不是 512 倍数，输出 buffer 为 R*512 元素）。
  - 未测 NaN/±Inf 输入语义（正常量化数据域 [-128,127]·scale 不会出现）；`elem` 内核的 clamp 用 MIN/MAX f32 指令，对 NaN 传播未做定义。
  - 未做耗时/带宽测量；节点数约 per-tensor 4、per-channel 5。

## 5. 集成建议（给 lead 同步 SDK）

- `tools/xmnpu_kernels_elem.py` + `tools/xmnpu_elem_ops.py` + `tools/test_xmnpu_elem.py` 可直接作为独立模块加入 sdk/xmnpu；`elem.elf` 放 `artifacts/xmnpu/kernels/`（5 个 canonical 配置；非 canonical 常量组合在测试侧用 `KE.build_elf_bytes(all_configs(cases))` 生成 union ELF，集成时按图内实际 cfg 生成）。
- 若要合入 `xmnpu_graph_compiler.py`：最小改法是在其 `OPS` 表注册 `elem_affine_f32`/`elem_mul_f32`，对每个 (op,cfg) 调用 `elem_ops._cfg_of(nd)` + `KE.kernel_name(cfg)` 并确保对应 union ELF 包含该内核（用 `elem_ops.elem_configs(ir)` 收集全部 elem 配置，`KE.build_elf_bytes(cfgs)` 生成 `elem.elf`；或固定纳入 5 个 canonical 内核）。
- 样例 plan（`i8_resadd_relu_W16_R256`：len=4096 i8 元素，`af/bf/y` = R*512*4 = 16384 B，`q` 4096 B）：
```
buf a 4096 in
buf b 4096 in
buf af__b 4096 zero
buf af 16384 out
buf bf__b 4096 zero
buf bf 16384 out
buf y 16384 out
buf q 4096 out
buf q__scale 256 in
buf q__zp 256 in
node n0_dense_s8_f32 dense_cvt.elf DenseS8ToF32Kernel <9 args> block=512 dispatch=8 traversal=0 shared=0x20000
node n1_dense_s8_f32 dense_cvt.elf DenseS8ToF32Kernel <9 args> block=512 dispatch=8 traversal=0 shared=0x20000
node n2_elem_affine_f32 elem.elf ElemAffineF32Kernel_c5ed4181 arg=tma:af:3:0:512,1,1:512,8,1,1:512,1,1,1 arg=tma:bf:3:1:512,1,1:512,8,1,1:512,1,1,1 arg=tma:y:3:2:512,1,1:512,8,1,1:512,1,1,1 arg=u32:0 arg=u32:0 arg=u32:0 block=512 dispatch=8 traversal=0 shared=0x20000
node n3_stock_quant_f32_i8 quant.elf Quant_Infloat_Scalefloat_Outint8_t_Gen arg=tma:q:1:2:16,256,1:16,256,1,1:16,1,1,1 arg=tma:y:3:1:16,256,1:16,256,1,1:16,1,1,1 arg=u32:0 arg=u32:8 arg=u32:16 arg=u32:0 arg=u32:256 arg=va:q__scale arg=va:q__zp block=32,1,1 dispatch=32,1,1 grid=32,1,1 shared=0x20000 interleave=1 traversal=2 subgrid=0 gridid=0
edge n0_dense_s8_f32 n2_elem_affine_f32
edge n1_dense_s8_f32 n2_elem_affine_f32
edge n2_elem_affine_f32 n3_stock_quant_f32_i8
```
（dense 节点 9 args 见 `xmnpu_dense.dense_args`，quant 的 `arg=u32:8` 为 geometry 的 rpb、`arg=u32:256` 为 R，详见 `xmnpu_quant_stock_ops.py`。`q__scale`/`q__zp` 是 `hex:` 常量缓冲，plan 中记作 `in`，测试经 `--in-file q__scale:q__scale.bin --in-file q__zp:q__zp.bin` 注入。）
- 注意：`tools/xmnpu_elem_ops.py` 的 plan 行生成复用了 graph compiler/quant_ops 的 plan 文本约定（buf/node/edge 行与 arg 字段顺序），若其语法随 kc-asm 改动而变，需要同步 `compile_graph` 的 lines 生成段（当前 plan 可直接被现有 runner 解析并通过真机验证）。

## 6. 图编译器接入（task-11，kc-elem，2026-12-18）

- `tools/xmnpu_graph_compiler.py` 注册 `elem_affine_f32` / `elem_mul_f32`（`GC.ELEM_OPS`；import `xmnpu_kernels_elem as KE`），最小增量修改，未碰 phase/tile/conv 块：
  - `elem_affine_f32`: `{"op":"elem_affine_f32","a":A,"b":B(可选),"out":Y,"len":L,"ka":..,"kb":..,"bias":..,"lo":..,"hi":..}`
  - `elem_mul_f32`: `{"op":"elem_mul_f32","a":A,"b":B,"out":Y,"len":L,"bias":..,"lo":..,"hi":..}`（忽略 ka/kb）
  - `a` 必需（兼容 `in:[a,...]` 的 `in[0]`）；`b` 缺省（或 `in` 只有 1 个）→ 自动创建 zero buffer `<out>__b`，语义 `b*kb=0`；`len` 默认 512，内核处理 `N=ceil(len/512)*512` 个 f32；`lo/hi` 默认 `±inf`，clamp 顺序 `min(max(s,lo),hi)`。
  - 运算次序（与 §1/§2 内核一致）：`t1=a*ka`、`t2=b*kb`、`s=(t1+t2)+bias`（mul：`s=(a*b)+bias`），每步 f32 RNE 无 FMA，然后 clamp。
- compile_graph：返回新增 `elem_configs`（`kernel_name→cfg`）与 `elem_elf`；节点注册 plan node 行同 §2：3 TMA（A/B/C = gid0/1/2，desc `512,1,1:512,R,1,1:512,1,1,1`）+ 3×`arg=u32:0` + extra `block=512 dispatch=R traversal=0 shared=0x20000`；`a`/`b` 的生产者为边（同 buffer 去重）。buffer 大小 `max(4096, N*4)`，`out` init `out`（0x55 sentinel），缺省 b 为 `zero`；input buffer 沿用 `hex:`→`--in-file` 机制。
- ELF 约定（`xmnpu_kgraph_run.cpp:378`：node 行的相对 elf 路径按 `--elf-dir DIR` 前缀查找）：
  - 图内所有 elem 配置都属于 5 个 canonical（`KE.CANONICAL_CONFIGS`：relu `87a89379`、identity `d6a2458e`、add `220bdbeb`、clamp_relu6 `95dca149`、mul `c8ca7392`）→ `elem_elf="elem.elf"`，引用预置 `artifacts/xmnpu/kernels/elem.elf`（8968 B，md5 `1b531a9c262023c8ed7d2da08d7ee6b0`）。
  - 任一非 canonical 配置 → 每图独立 `elem_<md5(",".join(sorted(kernel_names)))[:8]>.elf`，用 `KE.build_elf_bytes(cfgs)` 在内存生成（含该图全部 elem 内核；若同时有 canonical 也一起打包），同名文件可跨图复用缓存。
  - helpers：`GC.elem_elf_name(ir)`、`GC.elem_elf_bytes(compiled)`、`GC.write_elem_elf(compiled, out_dir)`（→ `(path, bytes)` 或 `None`）、`GC.elem_ref(nd, raw_a, raw_b)`；CLI 新增 `--emit-elf DIR`（输出 `elem-elf <path> (<n> B)`）。节点仍可用 `nd["elf"]` 显式覆盖（此时调用方自行提供/推送 ELF）。
  - 设备侧：canonical 图只需把预置 `elem.elf` push 到 `--elf-dir` 目录；非 canonical 图把 `write_elem_elf` 写出的 `elem_<hash>.elf` push 到同一目录（文件名互不冲突）。
- interpret：`GC.elem_ref` 为 numpy f32 逐运算参考（`astype(np.float32)` 每步舍入；`b` 缺省=零，尾部短读补零）；输出 buffer `max(4096, N*4)`，超出写入区的字节保持 0x55。下游 `stock_quant_f32_i8` 读前 `n=W*R` 字节：elem 写 `N` 个 f32，若 `L` 为 512 倍数则 `N=L`（如 64x40 C=16：len=40960，W=16 R=2560）；若 `L` 非 512 倍数，quant 的 `W*R` 需按所需元素数（N 或更小）给出。
- 测试：`tools/test_xmnpu_elem_graph.py`（独立 numpy 参考，不复用 KE/GC 参考路径）7 例：
  - `resadd_relu_C16_64x40`：i8 40960 (64x40, C=16, R=2560) → dense_s8_f32×2 → `elem_affine_f32`(ka=1,kb=1,bias=0,lo=0,hi=inf；非 canonical → `elem_c2516c94.elf`) → `stock_quant_f32_i8`(W=16,R=2560,scale=0.05,zp=0)；输出 y/q。
  - `pc_twohalf_C16_64x40`：同形状，dense×2 → `elem_affine_f32`(add: 1,1,0,-inf,inf) → `elem_mul_f32`(a=y,b=mvec,bias=0,lo=-inf,hi=inf；mvec[c]=1/scale，c<8→0.04、c≥8→0.09，channel-last 周期 16) → `stock_quant_f32_i8`(scale=1,zp=0,W=16,R=2560)；canonical add+mul → 预置 `elem.elf`；输出 ym/q。
  - `unary_relu_default_b`：i8 10240 (W=16,R=640) → dense → `elem_affine_f32`(relu canonical，b 缺省) → quant(scale=1,zp=0)。
  - `affine_mul_direct_f32`：直接 f32 2048；非 canonical affine(0.37,-1.25,2.5,-3,7) → 非 canonical mul(0.5,-2,2)；同图 2 个非 canonical 内核 → `elem_5d18d966.elf`。
  - `clamp_relu6_f32`：直接 f32 1536，canonical clamp_relu6 → `elem.elf`。
  - `tail_len1000`：len=1000（N=1024），尾部零输入 → clamp(0.75,-1,2)=0.75。
  - `same_cfg_twice`：同一非 canonical affine 配置两节点（图 ELF 去重）。
  - `--selftest` / `--local-only`：本地 **7/7 PASS**（interpret == 独立参考，plan/ELF 名/内核名断言，tail 检查；`--emit-elf`/`--emit-in-files` CLI 冒烟通过）。`--verify` 真机结果见 §7。
- 回归（local-only，2026-12-18 04:00–04:02，均 PASS）：`test_xmnpu_dense_cvt.py --local-only`、`test_xmnpu_gather_graph.py` 8/8、`test_xmnpu_conv_graph.py` 12/12、`test_xmnpu_elem.py --selftest`、`test_xmnpu_quant_stock.py --local` 49/49、`test_xmnpu_onnx_qconv.py` 19/19、`onnx_conv` 9/9、`onnx_gather` 12/12、`onnx_slice` 8/8、`onnx_groupconv` 8/8。

## 7. 图测试真机结果

- 2026-12-18 04:00 首次 `--verify`：设备约 03:50:53 重启后 `adb shell` 变为 uid 2000、`/system/bin/su` 不存在（`su -c id` rc=127 `/system/bin/sh: su: inaccessible or not found`；KernelSU 包 `me.weishu.kernelsu` 仍在，`adb root` 被 production build 拒绝），0/7（全部因 su 缺失，非内核/plan 问题）。
- 2026-12-18 08:28 root 恢复（`su -c id` = uid=0 ksu）后重跑：**7/7 PASS**（`tools/mlvenv/bin/python tools/test_xmnpu_elem_graph.py --verify`，设备 192.168.233.158:5555，flock `/data/local/tmp/fsr4_npu/.devlock` 串行）：
  - `resadd_relu_C16_64x40` y/q PASS；`pc_twohalf_C16_64x40` ym/q PASS；`unary_relu_default_b` y/q PASS；`affine_mul_direct_f32` y/z PASS；`clamp_relu6_f32` y PASS；`tail_len1000` y PASS；`same_cfg_twice` z PASS。
  - 同时 `tools/test_xmnpu_elem.py --verify` **18/18 PASS**（union elem.elf 12 kernels 20336 B md5 645b4d3d53ba104e3094721d601ada34；canonical `artifacts/xmnpu/kernels/elem.elf` 8968 B md5 1b531a9c262023c8ed7d2da08d7ee6b0）。
  - 结论：task-9（内核真机 18/18）与 task-11（图节点真机 7/7）真机 bit-exact 闭环完成。

## 8. 2026-12-22 task-73 切换审计、provenance 与 R=512 边界（kc-conv2）

### 8.1 `_fma32_par` 切换（task-73）逐位等价审计
- kc-ir 在 `tools/xmnpu_ops.py` 将 LRN/softmax/`_exp_poly_f32`/IN 的大张量 `fma=` 参数切到 `_fma32_par`（`_FMA32_PAR_MIN_LEN = 4096`：`len<=4096` 仍走 asm_param `fmaF32Kernel`，否则发 `elem_affine_f32` a=b=src、ka=scale、kb=0、bias=bias、lo=-inf、hi=+inf）。googlenet 新 plan `0fd768a73ce0350d6dc68a70108b7c96aaa21cc748c23600975101b2d77f6f2a`（3,070,977 B / 2227 bufs / 5283 nodes）中 288 个 elem 节点 + 24 个小 softmax fma + 1 个 scale。
- **硬件 fma 语义**：`xmnpu_kernels_param._fma_ops()` 生成 `vec_binary(0x00, ...)`（`0x602/00` f32 MUL）→ SYNC → `vec_binary(0x01, ...)`（`0x602/01` f32 ADD）→ SYNC，即**两次独立舍入**，不融合；`interpret` 同 `(a*scale)+bias`，elem 参考 `elem_ref` 为 `f32(f32(f32(a*ka)+f32(b*kb))+bias)`（每步 RNE）。对 `b=a, kb=0`：`f32(f32(a*ka)+f32(a*0))+bias`，有限 a 下与旧 `fmaF32Kernel` 逐位一致（`x + (-0)` 一般等于 x，边界见下）。
- 差异边界：(a) signed-zero：`a=+0, scale<0, bias=-0` 时旧 `dtype` 结果 -0、新 +0；(b) `a=±Inf/NaN` 时 `a*0=NaN` 污染输出（旧 fma 不乘 0）。LRN/softmax/exp/IN 中间值有界有限（softmax clamp [-18,12]；LRN 输入有限 f16；IN/rsqrt clamp），在 op 合约内；已在 `_fma32_par` 文档注明 finite-input 前提。
- 审计脚本：`/tmp/xmnpu_conv2_work/audit_fma_par_small.py`（old=monkeypatch 回旧 `_fma32`；new=当前 hybrid；覆盖 LRN、softmax R1..R8、`_exp_poly_f32`、IN 小图，L=8192/262080/77952/4097，±0/±65504/±1e-4 特殊值）：**有限输入全部 logical_equal=True**；`cp=4097` 被 softmax 校验拒绝。`/tmp/xmnpu_conv2_work/audit_googlenet_oldnew.py`：旧 plan `efade60954c94e475afbc895ecf2cf26d51e6d9d6bea9f4220a06846f0682fcf` vs 新 plan，输出 `prob_1`（2016 B payload / 6112 B buffer）**logical_equal=True, whole_equal=True**；解释耗时 1.784s→1.267s（结果 `/tmp/xmnpu_conv2_work/audit_googlenet/audit.json`）。
- 跨 15 模型 plan 的 asm_param/elem 扫描（`/tmp/kc_ir_t73_all`）：googlenet 288 elem+24 fma(≤128)+scale 1024；inceptionv1 288 elem+24 fma；ultraface 25 elem；candy/mosaic 975 fma（总 104k iters≈23ms）；densenet 4 scale 总 176k iters（max len=100352≈22ms，留 task-74）；efficientnet 24 fma+scale 1280；其余 scale≤1280；无其它大标量 fma。旧 googlenet 的 312 个 `_fma32` 节点变为 288 elem + 24 小 fma。

### 8.2 ELF provenance 与 guard（task-72）
- 动态 elem ELF 命名规则：`elem_<md5(",".join(sorted(kernel_names)))[:8]>.elf`；`elem.elf` 仅允许 `CANONICAL_CONFIGS` 集合；动态名必须与 `KE.build_elf_bytes` 字节级重放一致（section insertion order；不排序）。
- googlenet 新 plan：`elem_89eb343f.elf`（96,200 B，md5 `6e4c110d7464e9b654b98d40779eb2bd`，sha256 `cb6ca8d0f05d01a1170dfbcff125c26bd941b5af71ae3f4fc5824ef831783822`，58 kernels/288 nodes）；filename hash 与 `KE.build_elf_bytes` 重建 byte-identical 均 True。原型 `elem_c0d985b8.elf`（112,624 B，sha256 `a90e1772…`，68k/312n）亦验证。脚本 `/tmp/xmnpu_conv2_work/elem_elf_provenance.py`，map `elem_89eb343f_map.json` / `elem_c0d985b8_map.json`。
- kc-guard task-72 复核（notes/xmnpu-guard.md §9.26）：`elem_89eb343f.elf` provenance ok、`waiver=True` PASS waived=638（522 sync+116 ctrl）；对应 googlenet plan `--elf-root ... --allow-waiver` PASS waived=987（保留 `PLAN_LARGE_INSTANTIATE`×1）；原型 `elem_c0d985b8.elf` PASS waived=748。guard 不新增 SHA 白名单，改为 builder 逐字节 provenance。
- 单节点探针用动态名 `elem_18ca1867.elf`（2,544 B，md5 `edcc25179d87024c413eac5b268d0fa9`，sha256 `fa0232de769df83f9dd43b887aa0d3dddc7d67bc008dbe8683b9328a5da20c13`）通过 `run_guard_preflight(strict, allow_waiver=True)`：ok=True / errors=0 / warnings=0 / missing=0 / waived=22（既有 stock ISA policy 豁免；`--verify` 真机脚本此前用 `elem.elf` 名会被 `ELF_ELEM_PROVENANCE_MISMATCH` 拒，已改动态名）。

### 8.3 R=512 未真机测：单节点探针（已交 kc-model 队列，真机结果待回填）
- 此前端点：elem 真机单测仅 R≤8 + i8 R=300；googlenet LRN 需 R=512（L=262080）与 R=153（L=77952）。残余风险 = 大 R 下 TMA dispatch/线程块或尾 lane 行为。
- 探针 `/tmp/xmnpu_conv2_work/probe_elem_R512.py`（单节点 `elem_affine_f32`，b=a，ka=0.001234567、kb=0、bias=-0.5、lo=-inf、hi=+inf；输入含 ±0/±65504/±1e-4/±3.4e38 头 + 随机[-6,6]，有限输入）：
  - `R512_tail64`：L=262080 / R=512 / N=262144，plan sha256 `5db36cb8ca7bf43c21f6bd88002c561691412f8cc6192e44c0f7e1385bef499e`
  - `R153_tail384`：L=77952 / R=153 / N=78336，plan sha256 `992cd0742180054872d5f324ba9bf7ccf0208855bbd215a177d8816dd19e9de3`
  - `R512_tail0`：L=262144 / R=512（control；plan sha 同 tail64，差别只在 a.bin 尾 lane 非零）
  - 本地 `AP.interpret` == numpy 参考（整块 N*4 B）3/3 True；guard preflight 3/3 ok（22 waived）；产物 `/tmp/xmnpu_conv2_work/probe_R512/`（含 `probe.json`、`guard_preflight.json`）。
  - 真机执行：由 kc-model 持锁/单次/timeout15/前后 health（boot_id 一致+uid=0）运行；**截至 02:55 未执行，结果待回填本节**。

## 9. R/tile 行数上限守卫（kc-elem，2026-12-22 02:38 落盘，03:15 补测试）

- 问题：`tools/xmnpu_elem_ops.py` 的 `_elem_layout` 原用 `R=max(1,ceil(len/512))` 直接写入 TMA 描述符 `P1/P2[1]=R`（u16）；`R>65535`（len>33,553,920）会被静默截断/回绕，且 `len<0` 非法。
- 修改（`tools/xmnpu_elem_ops.py`，仅本文件）：
  - `MAX_ELEM_R = 65535`；`_check_r(R)`：`1..65535` 之外 `ValueError("elem: R=%d out of range 1..65535 (TMA u16 row field; max len=33553920)")`。
  - `_elem_layout(L)`：`L<0` → `ValueError("elem: len=%d < 0")`；`R=ceil(L/512)` 经 `_check_r`，不再截断。
  - `elem_tma_extra(R)` / `elem_extra(R)` 入口调用 `_check_r`；`compile_graph` 经 `_elem_layout` 自动 fail-closed（旧 plan 的合法形状不变：`R<=65535` 的 plan 字节/内核名无变化）。
- 本地测试（`tools/test_xmnpu_elem.py` 新增 `selftest_r_guard()`，在 `--selftest/--local-only/--verify` 均先跑）：
  - `_elem_layout(-1)`、`_elem_layout(512*65536)` 抛 `ValueError`；`_elem_layout(512*65535)==(65535,33553920)`；`elem_tma_extra(0/65536)`、`elem_extra(0/65536)` 抛 `ValueError`；`compile_graph(len=512*65536)` 抛 `ValueError`；R=65535 的 TMA 串 `...:512,65535,1,1:512,1,1,1`。
  - 运行：`tools/mlvenv/bin/python tools/test_xmnpu_elem.py --selftest` → 18 cases CPU OK + `[r_guard] OK`（union elem.elf 12 kernels/20336 B/md5 `645b4d3d53ba104e3094721d601ada34`）；`tools/test_xmnpu_elem_graph.py` 7/7 本地 PASS（未触设备）。
  - 真机：未跑（本改动不改变合法形状的内核/参数；既有真机 18/18、图 7/7 结果仍有效；如需真机复跑须 lead 放行）。
- 注：本机入口 `elem_args` 仍固定 3 描述符 + 3×u32；任何「节点内多描述符/多行」扩展（P2 研究）需另立 ABI/模板，不复用此守卫。
