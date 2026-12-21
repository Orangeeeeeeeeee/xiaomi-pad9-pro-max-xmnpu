# xmnpu 运行期标量参数 ABI 与 FMA/Clamp 内核（kc-param-kernels）

日期: 2026-12-17；作者: kc-asm；设备 `192.168.233.158:5555`，目录 `/data/local/tmp/fsr4_npu/xmnpu`。
代码: `tools/xmnpu_kernels_param.py`（`--selftest` / `--build` / `--verify`），产物 `artifacts/xmnpu/kernels/asm_param.elf`
（3456 B，md5 `ae89d10615f1b544d40493d0e11aab40`，3 个内核）。
汇编器: `tools/xmnpu_asm.py` 的 `copykernel_asm(..., pre_prologue=...)` 新增钩子（默认行为仍与原版 32-word
copyKernel 逐字一致；本文件所有实验均用该钩子 / 自写指令流，无手改字节）。

## 1. 结论速览（真机验证）

| 结论 | 证据 |
|---|---|
| inline 参数在 kernel 第一条指令前由硬件按 **sreg 槽号 = .k_arg word slot** 预载到 **s0..s7** | 无 prologue 内核 `v2 = s6 + 0`（`602/14 mode=0`）再 store，scale@slot6=0x12345678 → out=78 56 34 12；`s0=out VA, s2=in VA, s4=len, s6,s7` 全部对 |
| u64 参数占 2 个 word（dtype=3）；u32 占 1 个 word（dtype=2）；**按 slot 号而非顺序**映射到 sreg | slots [0,2,4,7,8] 实验：s7=arg@slot7 的值，s6/s8 为残值；slots [0,2,4,6,7,8,9] 只预载 s6/s7，s8/s9 为残值（s8=0x01001080, s9=0x60 类） |
| **slot ≥ 8 不预载**，读出硬件内部残值 | 5 参数 slots [0,2,4,6,8] 探针：s6=0x11223344 ✓，s8=0x01001080 残值 |
| copyKernel prologue 覆盖 s6/s7/s8（以及 s10,s250 等），**s0..s5 存活** | prologue 后读 s0..s5,s8：s0=0x1000,s2=0x2000,s4=0x10(len),s8=0xff(残值)；s6=7/s7=0/s10=-1 |
| 参数在 prologue 前用 `602/14 mode=0`（`v[dst] = s[slot] + 0`，v15=0）转存到 vreg 后可在 loop 中使用 | `fmaF32Kernel` 的 s6→v2、s7→v3 预存；`pre_prologue` 在 prologue 前执行 |
| **len 必须放 slot4 且必须 u64（word4/5，word5=0）**；循环计数是 64-bit 对 | L45 实验：u32 len@slot4 + dummy u32@slot5：dummy=0 → copy 300B 正常（fnv `daa42181fdb068bb` changed 298）；dummy=1 → StreamSync=14 ~5.48s 全 0x55。说明 d02/13 0x6004 / 0xc004 覆盖 word4+word5 |
| 循环计数读地址固定在 word4 (`0x6004`/`0xc004`)，不能挪 | L8 实验（idx8 改 low=0x6008、idx26 改 low=0xc008，len u64@slot8）→ StreamSync=14 ~5.49s，无输出 |
| 因此运行期标量只能放 **slot6 / slot7（u32）**；或 **u64 @slot6**（占 word6/7，做单个 64-bit 标量） | `ARGS_FMA=[0x0300,0x0302,0x0304,0x0206,0x0207]`；`ARGS_SCALE_U64=[0x0300,0x0302,0x0304,0x0306]` |

### .k_arg 与 runner 命令行映射

`0x0300` = dtype 3 (u64) @slot0；`0x0302` = u64 @slot2；`0x0304` = u64 @slot4；`0x0206` = u32 @slot6；`0x0207` = u32 @slot7。
runner 参数顺序按 `--arg` 出现顺序（out/in 为 `ptr:out:4096:out` / `ptr:in:4096:in`）。

```
# fmaF32Kernel: .k_arg = [0x0300,0x0302,0x0304,0x0206,0x0207]
--arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300 \
--arg u32:<f2u(scale)> --arg u32:<f2u(bias)> --in-file in:param_in.bin --out-file out:param_out.bin

# scaleF32U64Kernel: .k_arg = [0x0300,0x0302,0x0304,0x0306]
--arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300 --arg u64:<f2u(scale)> ...
```
（u32 负数 f32 bits 用无符号十进制传，runner 接受如 `u32:3217031168`。）

## 2. 预载 + 转存配方（DSL）

```python
pre = [A.movi_v(15, 0), A.sync()]
for dst_vreg, slot in [(2, 6), (3, 7)]:
    pre.append(A.vec_binary(0x14, reg=dst_vreg, src_a=slot, src_b=15, mode=0))  # 602/14 mode=0: v=dst <- s[slot]+0
    pre.append(A.sync())
a = A.copykernel_asm(pre_prologue=pre, post_sync=[...], elem_bytes=4, stride=4)
```
- 内核需声明 `vreg=16`（使用 v15 及 v6/v7 等；vreg 声明不足会 StreamSync=14）。
- `pre_prologue` 在 prologue（0x00..0x78）之前发射；prologue 的 s6=7/s7=0 步长初值与标签分支 `d44 → epilogue` 自动顺移。
- `.k_arg` 用 `A.make_arg_raw([...])` 直接写 slot/dtype 字（`A.make_arg(slots,dtype=3)` 只适用于全 u64 等宽参数）。
- 原理：硬件在 kernel 首条指令前把 IB 参数命令写入的常量/寄存器槽装进 s0..s7；`d02/13` 在 prologue 里已把 word4 `0x6004` 读入 s250（循环计数初值），循环尾 `d02/13 0xc004` 读下一个 block 的计数值（64-bit，word4+word5 连续）。word5 非零会破坏计数/提前退出 → 挂死或 StreamSync 错误。

## 3. 内核与真机结果（`python3 tools/xmnpu_kernels_param.py --verify`）

输入 `/tmp/kc-asm-param/param_in.bin`：300 个 f32 值（len=300 元素 = 1200 B），循环模板包含
`0.0, -0.0, ±1, ±0.5, 2, 3.5, -123.25, ±1e10, ±1e-30, ±1e20, ±3e38, ±65504, π, -e, 100, -999.5, 42`。
对拍：`mismatch_bytes=0 tail_changed=0 changed=1200`（out 前 1200B 与期望逐字节相等，其余 0x55 哨兵未动）。

| 内核 | 参数 | 算法 | 真机结果 |
|---|---|---|---|
| `fmaF32Kernel` | u64 out@0, u64 in@2, u64 len@4, u32 scale@6, u32 bias@7 | v0=load; sync; `602/00`(f32 MUL) v0=v0*v2; sync; `602/01`(f32 ADD) v0=v0+v3; sync; store | 3/3 PASS：scale/bias = (2,1), (-1.5,0.25), (0.5,-2)；逐位等于**分步 f32 舍入** `round32(round32(x*scale)+bias)`（与 double 一次算 `x*s+b` 舍入差 12–13 ulp，硬件确为两步舍入） |
| `scaleF32U64Kernel` | u64 out@0, u64 in@2, u64 len@4, **u64 scale@6**（低32=f32 bits，高32=0） | v0=load; sync; `602/00` v0=v0*v2; sync; store | 2/2 PASS：scale=2.0, -1.5；逐位=round32(x*scale) |
| `clampFmaF32Kernel` | 同 fmaF32Kernel | pre 加 `movi_v(4,f2u(0.0))=0`,`movi_v(5,f2u(6.0))=0x40c00000`; post 加 `602/03`(f32 MAX) v0=max(v0,v4); sync; `602/02`(f32 MIN) v0=min(v0,v5); sync | 2/2 PASS：(2,1) 与 (-1.5,0.25)，clamp 到 [0,6] |

总 **7/7 PASS**。ELF: `artifacts/xmnpu/kernels/asm_param.elf` 3456 B md5 `ae89d10615f1b544d40493d0e11aab40`。

指令编码（`vec_binary` 生成）：`word(0x602, b4, low=(srcB<<12)|(mode<<8)|srcA, reg=dst, b5l=0xF)`。
- `602/00` f32 MUL, `602/01` f32 ADD, `602/02` f32 MIN, `602/03` f32 MAX（kc-isa2 §9 真机表；本文件再次真机确认 00/01/02/03）。
- `602/14 mode=0`: `v[dst] = s[srcA] + 0`（srcB=v15=0；mode=0 时 srcA 字段=sreg 号）。
- VMEM 4B load `b4=0x00 low=0x04000802`（sreg2=in VA）、store `b4=0x00 low=0x04000800`（sreg0=out VA）；stride s6=4。

## 4. 失败布局与教训（避免重踩）

1. `len` 用 u32 放 slot4 且后面紧跟其他标量 → word5 非零 → d02/13 64-bit 循环计数错 →
   StreamSync=10 或 14，~5.5–5.8s 超时且 out 保持 0x55。
   - `fma64`（len u32@4, scale u64@5, bias u32@7）与 `clampBound`（len u32@4, scale u32@5, bias u32@6, hi u32@7）均为 StreamSync=10 (~5805ms)。
   - L45 dummy=1 复现 StreamSync=14 (~5483ms)。**结论：len 固定 u64@slot4。**
2. 把循环尾 `d02/13` 的地址改到 `0x6008/0xc008`（想把 len 挪 slot8）→ StreamSync=14 (~5485ms)。循环控制硬编码在 word4。
3. `s8` 曾误当 bias slot：硬件不预载 slot8，读到残值 0x01001080 等；第一版 `build_fma` bias 默认 slot8 时 out 变成 `2*x`（bias 未生效）。改成 slot7 即正确。
4. u64 参数必须对齐：`u64` 放 slot6 时占 word6/7 → s6=低32、s7=高32；高32 必须 0（本模块仅用低32 f32 bits）。若同时需要 bias，则改用 u32 scale+u32 bias@6/7 的 `fmaF32Kernel`。
5. **大 len 不可用于 asm_param 标量内核（2026-12-22 googlenet StreamSync=10 教训）**：
   反汇编确认 `fmaF32Kernel`/`scaleF32U64Kernel` 是 copyKernel 风格的**单元素/轮**
   标量 VMEM 循环：循环计数 = u64 `len`（word4），`block=128` 的每个线程都独立重跑
   同一段标量循环（并不分摊元素），FMA 每轮含 3 个 `d60/01` sync（MUL/ADD 各一次），
   scale 每轮 2 个 sync；VMEM 标量 load/store 每次 1 个元素，无 TMA/512-lane 向量化。
   此前 `xmnpu_kernels_param.py --verify` 只验证过 `len=300`（以及 googlenet 里
   `scaleF32U64Kernel len=1024`），从未验证大 len。googlenet LRN 展开产生 288 个
   `fmaF32Kernel`（`len` 262080×144、200704×72、77952×72，共 57,802,752 轮，
   173M 次 sync；另有 softmax 24 个小 fma），真机首段在 3806ms 以
   `StreamSync=10` 看门狗超时（rc=8，设备无重启）；同 plan 本地解释正确。
   **结论：`fma_f32`/`scale_f32` 的 len 超过几千即应视为性能事故风险**；经验上仅
   用于 len ≤ 4096（更保守 ≤ 1024）的小规模场景，且不得出现在上千万元素的展开链中。
6. `scale_f32`（`scaleF32U64Kernel`）同样是单元素/轮标量循环（2 sync/元素），
   风险与 fma 相同；`tile_div_bcast` 的大 len 以及 reduce-mean 的 `scale_f32`
   必须改为 512-lane 向量路径（见 §7）。

## 7. 大 len 向量化替代（512-lane，2026-12-22）

- 推荐将 `fma_f32` 在 plan 展开期替换为 512-lane 稠密仿射内核：
  `elem_affine_f32`（kc-elem 的 `ElemAffineF32Kernel`，真机已验证 R≤9600，
  f32 512-lane，3 TMA + 3 u32，R=ceil(len/512)，尾部按 512 向上取整）。
  取 b=a、ka=scale、kb=0、bias=bias、lo=-inf、hi=+inf 时，对有限输入逐位等于
  `round32(round32(a*scale)+bias)`；验证过的 googlenet 所有 fma 节点 len≤262080
  → R≤512，远低于 9600 上限。
  * 等价性边界（kc-asm 2026-12-22 审核）：因多算了一项 `a*0` 并多一次加法，
    (a) 对非有限输入 a=±inf/NaN 不再与两步 fma 等价（±inf*0→NaN；NaN 还可能被
    clamp 的 min/max 改写）；(b) 有限输入下存在 signed-zero 差异：如 a=+0、
    scale<0、bias=-0 时原 fma 得 -0，elem 得 +0。输入均为有限且无符号零可观测时
    可按逐位等价使用；否则应使用只含 A 输入的表达式 `a*p6+p7`
    （`tile_pointwise` 运行期参数方案，kc-asm 已本地 8/8 ops PASS、n=1000 逐位
    一致；同样需 guard 对动态 ELF 审核）。
  * 尾块：elem 按 N=R*512 行分配/计算，尾部（非 512 倍数）会写满填充区；
    逻辑 len 之后的字节不得被下游/输出比较读取；R 超过 9600 前需按行分带。
- `scale_f32` 可用同一 `elem_affine_f32`（b=a, ka=scale, kb=0, bias=0）替代；
  或使用 `tile_pointwise` 的 `a*p6`。`div_bcast` 应走
  dense_f16_f32 → elem_affine(scale=inv) → dense_f32_f16。
- `tile_exp`/`softmax`/LRN/InstanceNorm 中的 `_fma32`（含 `_zero_vec_f32`）、
  `_rsqrt_piecewise_f32`、`_exp_poly_f32` 及 reduce-mean 的 `scale_f32` 是同一
  标量风险路径；展开期统一改走上述 512-lane 替代后，这些 ops 对任意大 len
  不再产生标量 fma/scale 循环。`reduce` 的 sum/max/min 与 pad/resize 本身使用
  copy2d/gather/tile 512-lane，无此问题。

## 5. 设备执行方式

统一锁方式（每次真机跑都套）：
```
adb -s 192.168.233.158:5555 shell 'su -c "({ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu; \
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; \
  timeout 12 ./xmnpu_elf_run --elf asm_param.elf --kernel fmaF32Kernel \
  --arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300 \
  --arg u32:1073741824 --arg u32:1065353216 \
  --in-file in:param_in.bin --out-file out:param_out.bin --dump out:16; } 0< /data/local/tmp/fsr4_npu/.devlock)"'
```
`tools/xmnpu_kernels_param.py --verify` 自动 push ELF+输入、套锁运行、pull 输出、逐字节对拍。

## 6. 未决问题

- slot ≥ 8 的参数是否可经 `d02/06` / `d02/13` 从 param 窗口 `0x6000+slot` 读入 sreg（未验证；loop 内额外读 0x6002/0x6006 曾有 StreamSync=14/挂死记录，不建议在未确认前尝试）。
- `d02/13` 的精确位宽/装载宽度（由 L45 行为推断为 64-bit，读地址 `0x6004` = word4/5）；prologue 里 `d02/13 s250,0x6004` 与循环尾 `d02/13 s250,0xc004` 的具体地址生成规则（0xc004 = 0x6004+0x6000? 未见文档）。
- 仅在 1 block / dispatch={1,1,1} / traversal=1 / 128 threads 下验证；多 block (dispatch>1) 时循环尾 0xc004 是否给 per-block 计数未测；TMA/mem 模式参数 (mode=1) 的预载行为未测。
- f32 MIN/MAX 对 NaN/±0 的返回规则未测；`exp_fma` 假设分步舍入与 IEEE RN。
- u64 标量高 32 位非零时的行为（是否影响 s7 / 是否被截断）未测。
- 运行期 clamp 上下界同时可变受槽位限制（len 占 word4/5 后只剩 slot6/7 两标量）；若需要 lo/hi 运行期可变，只能放弃 scale/bias 之一，或另找到参数窗口读取方式。
