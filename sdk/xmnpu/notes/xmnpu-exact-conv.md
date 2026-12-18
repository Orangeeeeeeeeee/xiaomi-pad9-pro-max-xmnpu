# xmnpu 精确卷积内核（kc-fsr402-exactconv / task-14；task-15 真 exact 修正）

> **真 exact 对拍（fsr4_ref）vs f32sum 诊断的差异与修复（2026-12-18 09:02，task-15）**
>
> - 修正前：内核 `reference_exact`/代码对拍的是 `tools/xmnpu_fsr402_approx.py` 的 **f32sum 近似参考**
>   （去量化权重先乘 w_scale、通道对 + 4 相位树和、p3/p6 部分和内核先乘 w_scale、p6 host 先乘 in_scale 再加 bias）。
>   该路径只是诊断近似：f32sum vs fsr4_ref 真 exact 在 320x240 p6 有 3/76800 个 1-LSB 翻转、p13 452/614400
>   （见 `notes/xmnpu-fsr402-approx.md` §3 表）；两个 seed 未暴露不代表语义正确。
> - 真 exact（`tools/fsr4/fsr4_ref.py`）语义：
>   - `run_p0` = `conv2d_fp32_sequential`：按 ky/kx 顺序、通道成对 `acc += (x[c0]*w[c0] + x[c0+1]*w[c0+1])`
>     逐次 f32 舍入累加到**单一累加器**，再 `rint_s8((acc + bias) * f32(1/out_scale))`；不是树和。
>   - `run_fusedconv`（p3/p6）：**int32 累加 i8×i8** 得 acc → `v = (acc.astype(f32) * w_scale) * in_scale + bias`
>     （两次独立 f32 乘、再加 bias）→ `rint_s8(v * f32(1/s0|1/s1))`，先乘 `1/s` 而非除法；
>     权重去量化在累加之后，不能预乘到每通道积。
> - 修复（`tools/xmnpu_exactconv_ops.py`）：
>   1. 单一 f32 累加器 v2：按 phase_base+0..3 顺序累加；每相位通道成对 `v8=x0*w0; v15=x1*w1; v8+=v15; v2+=v8`。
>      f16 权重时与 `run_p0` 的 ky/kx→成对 c 顺序逐位一致；s8/u8 权重时 i8×i8 积与全相位和 < 2^24，
>      f32 累加与 int32 累加逐位一致（顺序无关），再在 epilogue 乘 w_scale。
>   2. 权重转换不再预乘 w_scale；s8/u8 权重按原始 i8 整数→f32。`phases<4` 或 `phase_base>0` 输出原始整数部分和。
>   3. 完整 4 相位内核 epilogue 严格顺序：
>      s8/u8: `acc *= f32(w_scale)` → `acc *= f32(post_scale)`（如 in_scale，第二次独立乘）→ `acc += f32(f16(bias))`。
>   4. host 对 p6 部分和：`v = (((p01+p23) * w_scale) * in_scale) + bias`；量化乘 `1/s` RNE clamp。
> - 验证结果（全部 0 mismatch vs fsr4_ref 真 exact）：
>   - 离线仿真：64x40 seed0 与 320x240 seed7 的 p0/p3/p6，额外随机输入 seed=1 同分辨率，全部 0 mismatch
>     （p0 0/10240 & 0/307200；p3 0/5120 & 0/153600；p6 0/2560 & 0/76800）；57 组随机 spec 位相等。
>   - 真机（新 ELF `artifacts/xmnpu/kernels/exactconv.elf` **40496 B md5 `f6595503b719600d4713179bad27e61b`**）：
>     合成 9/9 C.bin 逐字节 PASS；真实 pass 64x40 与 320x240 的 p0/p3/p6 设备输出 C.bin 与
>     `EO.reference_exact` 位相等，host 量化 vs fsr4_ref 真 exact 全 0 mismatch（详见 §7）。
> - 旧 ELF（44080 B md5 `fe035d2cca3c4529c2c354b78d89751e`）为 f32sum 语义版本，已被本版本取代。
>
> 交付物：`tools/xmnpu_exactconv_ops.py`、`tools/xmnpu_kernels_exactconv.py`、
> `tools/test_xmnpu_exactconv.py`、`artifacts/xmnpu/kernels/exactconv.elf`、本 notes。

## 1. 目标与语义

FSR4 的 p0 / p3 / p6 每个 pass 是一个 2x2 stride2 的 f16 卷积（k2s2）：
4 个相位各做一次 1x1 卷积（Cin 通道点积 + bias），然后 f32 缩放 + RNE 量化成 int8。
**对拍基准是 `tools/fsr4/fsr4_ref.py` 的真 exact**（参考 npz：`tools/fsr4/tests/fsr4_ref_64x40_seed0.npz`、
`fsr4_ref_320x240_seed7.npz`，由 `R.run_model` 生成）：

- **run_p0** (`conv2d_fp32_sequential`)：f16 输入/权重→f32；单 f32 累加器；ky,kx∈{0,1} 顺序；
  每相位内通道成对 `p = x[c0]*w[c0]`; 若 c0+1<C: `p = p + x[c0+1]*w[c0+1]`; `acc = acc + p`；
  最后 `v = (acc + bias) * f32(1/out_scale)`；`rint_s8(v)`（ties-to-even + clamp [-128,127]）。
  f16 乘/加不可重排，必须保持该顺序（树和会与真 exact 在边界不同）。
- **run_fusedconv**（p3/p6，`conv2d_int32` k2s2）：i8×i8 先 int32 累加得 acc（四相位全加，与顺序无关）；
  `v = (acc.astype(f32) * f32(w_scale)) * f32(in_scale) + bias_f32`（两次独立 f32 乘，再 bias f16→f32）；
  `rint_s8(v * f32(1/scale))`，scale 为单 `out_scale` 或两半 `quantOutputScale0/1`（按 Cout//2 分半）。
  p3: w_scale=0.0033439691178500652, in_scale=0.021448098123073578；
  p6: C=32 OC=64, w_scale=0.003348411526530981, in_scale=0.017254404723644257,
  两半 scale 0.017495272681117058 / 0.025647982954978943；p0 out_scale=0.012475206516683102。
- **f32sum 仅作诊断近似**（`tools/xmnpu_fsr402_approx.py`）：先乘 w_scale 去量化、4 相位树和；
  与真 exact 在 320x240 p6 有 3/76800 个 1-LSB 翻转（p0/p3/p9/p11 为 0）。内核不再以此为目标。
- 实现方式：f32 乘/加无 FMA（独立 `602/00`、`602/01`）；s8/u8 权重转 raw i8→f32，积和 < 2^24 精确；
  epilogue 两次独立乘法与参考顺序一致，**无减法**。

## 2. 内核设计（512 lanes / block）

模板来自 `DemoAddKernel`（112 词 stock ELF：3 TMA 描述符 + 3 u32 参数）。内核保留模板
prologue（w0–54）与 epilogue（w68–111），替换 body（w55–67）并补 NOP 到 16 词对齐。

- **参数/ABI**：`.k_abi = make_abi(sreg=32, vreg=16, dsmem=128, control=0x2630, mode=0x18)`；
  `.k_info = (0,0,7)`；`.k_arg = make_arg_raw([0x300,0x302,0x304,0x206,0x207,0x208])`
  （3 个 8B TMA 描述符 slot 0/2/4，3 个 u32 slot 6/7/8，运行时传 0）。6 参数与 dense/phase 单 tile 模板一致。
- **lane 映射**：`l = r*OC + o`（`r = l // OC ∈ [0,R)`，`o = l % OC`，`R = 512 // OC`），每 block 处理 R 个像素。
  用 f32 RNE 技巧从 lane 序号算 `r`：`r = RNE_f32(f32(l) * (1/OC) + (-0.5 + 0.25/OC))`（`758/0b` → `602/00` → `602/01` → `756/0c`），
  `r*OC` 用 `602/0e`（整数乘），`o = l - r*OC` 用 `602/1a`（`a - b`）。`R=512/OC` 整除、`1/OC` 为 2 的幂（OC=8/16/32/64）时精确。
- **DSMEM 窗口**（8KB/arg，基址 arg0=0x0000, arg1=0x2000, arg2=0x4000）：
  - A（输入，4 相位平面）：偏移 `in_elem * ((phase_base+k)*R*C + r*C + c) + 0x0000`；
    TMA 4D 描述符 `P1={R*C, n_blocks, 1}`, `P2={R*C, n_blocks, P, 1}`, `P3={R*C, 1, P, 1}`，
    即 blockIdx 沿 dim1（像素块），相位沿 dim2（连续子平面）。
  - B（权重）：偏移 `0x2000 + w_elem*(k*C*OC + c*OC + o)`；每 block 行 = `w_elem*P*C*OC` 字节 (+ bias `2*OC` 字节)。
    默认 **replicated** 模式：`P1={row_elems, n_blocks, 1}`, `P2={row_elems, n_blocks, 1, 1}`, `P3={row_elems, 1, 1, 1}`，B buffer 为 n_blocks 份；
    可选 **broadcast** 模式（`P1[0]=0` 试探 row pitch=0，未真机验证，仅 1 block 语义正确）。
  - C（输出）：偏移 `0x4000 + out_elem*l`；`P1={512, n_blocks, 1}`, `P2={512, n_blocks, 1, 1}`, `P3={512, 1, 1, 1}`；
    f32 输出 `a20 b4=0x00 b3=4`, f16 输出 `a20 b4=0x50 b3=2`。
- **计算流程（单累加器，严格真 exact 顺序）**：
  - 每通道：`a00 load x (T=9)`、`a00 load w (T=10)`、两次 `602/14` 偏移前进、`SYNC_TMA`（b5l=4）、
    CVT（x：f16 `758/02` / s8 `758/09` / u8 `758/08`；w：f16 `758/02` / s8 `758/09` / u8 `758/08`；
    s8/u8 权重**不**乘 w_scale）。
    *每 2 load 后 1 个 SYNC_TMA，与真机已验证的 DemoAdd 模式一致（4-load 批次未真机验证，故不采用）。*
  - 初始 `movi_v(2, 0)`；相位 p=phase_base+k 顺序：
    通道成对：`v8 = x0*w0`；`v15 = x1*w1`；`v8 = v8 + v15`；`v2 += v8`（奇数 C 收尾单通道 `v2 += v8`）。
    相位间 x 偏移前进 `(R*C - C)*in_elem`（权重偏移连续自动前进）。
  - 每相位独立 `x0/x1/w0/w1` vreg（v9–v11/v13/v14/v15），相位结束验证输出累加器 v2。
  - epilogue（**仅 phases==4 且 phase_base==0**）：
    1. s8/u8 权重：`movi_v(1, f32_bits(w_scale))` + `602/00 v2 = v2*v1`；
    2. post_scale 非空：`movi_v(1, f32_bits(post_scale))` + `602/00 v2 = v2*v1`（第二次独立乘）；
    3. bias 非空：`a00 b4=0x50` 在 B 窗口尾部 T=9 load f16 → SYNC_TMA → `758/02` → `602/01 v2 += v15`；
    4. f16 输出：`744/0c`；
    部分相位内核（phases<4 或 phase_base>0）不执行以上任何乘法/加 bias，输出原始整数累加 f32。
  - 收尾：`A.sync()` → `a20 store`（T=0）→ `SYNC7` → `SYNC3`。
- **指令编码速查**（详见 `notes/xmnpu-dense-cvt.md`）：
  - `a00 b4=0x50 b3=2 low=0x02100000|(T<<12)` = f16 load（T=vreg 字节地址）；
    `b4=0x30 b3=1 low=0x01100000|(T<<12)` = s8/u8 load；`b4=0x00 b3=4 low=0x04100000|(T<<12)` = f32 load；store 用 `a20` 同字段。
  - `758/02` f16→f32、`758/08` u8→f32、`758/09` s8→f32、`758/0b` s32→f32、`744/0c` f32→f16、`756/0c` f32→s32(RNE)。
  - `602/00` f32 MUL，`602/01` f32 ADD，`602/0e` int MUL，`602/14` int ADD，`602/1a` int SUB (srcA-srcB)，`602/1d/1f` s32 MIN/MAX。
  - 同步：`SYNC_TMA = word(0xD60,0x01,0,reg=0,b5l=4)`；`SYNC7 = b5l=7`；`SYNC3 = word(0xD60,0x02,0,reg=0,b5l=3)`；
    普通 `A.sync()` (b5l=1) 仅用于 ALU 后 store 前。
- **分支**：模板中 `d44/d4c` 为 PC 相对；body 变长后目标随之移动；保留 w68 的 `d4c b4=06` 循环回边，无需改立即数。

## 3. 生成的内核（exactconv.elf）

`tools/xmnpu_kernels_exactconv.py --build` → `artifacts/xmnpu/kernels/exactconv.elf`
（**40496 B，md5 `f6595503b719600d4713179bad27e61b`**，6 内核）：

| 内核名 | body 词 | text 词 | R | A B | B B | C B | 用途 |
|---|---|---|---|---|---|---|---|
| `ExactConv_f16_wf16_p4_c16_o16_f32_biasKernel` | 744 | 848 | 32 | 4096 | 2080 | 2048 | p0（f16→f32+bias，单累加器顺序；host 量化） |
| `ExactConv_s8_ws8_p4_c16_o32_f32_bias_scaleKernel` | 748 | 848 | 16 | 1024 | 2112 | 2048 | p3（4 相位；epilogue `(acc*ws)*in_scale+bias`） |
| `ExactConv_s8_ws8_p2_c32_o64_f32Kernel` | 732 | 832 | 8 | 1024 | 4096 | 2048 | p6 上半（phase_base=0，原始整数部分和） |
| `ExactConv_s8_ws8_p2_b2_c32_o64_f32Kernel` | 734 | 848 | 8 | 1024 | 4096 | 2048 | p6 下半（phase_base=2，原始整数部分和） |
| `ExactConv_f16_wf16_p1_c16_o16_f32Kernel` | 202 | 304 | 32 | 4096 | 512 | 2048 | 最小验证（P=1 无 bias） |
| `ExactConv_f16_wf16_p4_c16_o16_f16_biasKernel` | 745 | 848 | 32 | 4096 | 2080 | 1024 | f16 输出验证 |

描述符字符串由 `EO.tma_arg_strings(spec, n_pix)` 生成（`tma:NAME:FMT:GID:P1:P2:P3`）；
buffer 大小由 `EO.buf_bytes(spec, n_pix)` 给出。

## 4. 指令级仿真器与验证

`tools/xmnpu_exactconv_ops.py` 内置 `simulate_kernel(spec, x_planes, w_phases, bias)`：
16 个 uint32[512] vreg + 8KB/arg DSMEM 窗口（A@0x0000, B@0x2000, C@0x4000），
逐 block 按 word 解释本内核用到的全部指令（load/store/602/600/702/758/744/756/D60/D40 分支），
窗口越界断言、TMA 语义 p1/p2/p3 用同一套公式，最后按 (R,OC) 还原为 [n_pix,OC]。

`tools/test_xmnpu_exactconv.py`（离线，无需设备）：
- `selftest`：6 内核在 2 个随机 spec 上 sim==ref 位相等；ELF parse/对齐/元数据检查。
- `elf`：6 内核 k_abi/k_info/k_arg 与 `EO` 常量一致、body 长度=text/8、描述符字段数、buffer 字节数、窗口 ≤8192B。
- `matrix`：57 组 spec×n_blocks（1/2/3）随机数据 sim==ref 位相等（含 P=1/2/4、phase_base、f16/s8/u8 输入、
  f16/s8/u8/f32 权重、w_scale、bias、post_scale、f16 输出、broadcast、奇数 C、OC=8/16/32/64）。
- `tree`：整数精确部分和一致性：s8 权重下 `P2(pb0)+P2(pb2)` 原始整数部分和再 `*w_scale` == `P4` 输出（位相等）；
  f16 权重因需顺序累加不适用。
- `real`：真实 FSR4 pass p0/p3/p6 权重+输入，经 host 量化后与 `tools/fsr4/fsr4_ref.py` 的**真 exact**
  （`R.run_model` 的 pass00/pass03/pass06）对拍：
  - `fsr4_ref_64x40_seed0.npz`：p0 0/10240，p3 0/5120，p6 0/2560；
  - `fsr4_ref_320x240_seed7.npz`：p0 0/307200，p3 0/153600，p6 0/76800；
  - `--extra-seed 1`（同分辨率随机输入）：两种分辨率 p0/p3/p6 全部 0 mismatch。
- 真机（`--verify`，2026-12-18 09:02 用新 ELF 重测）：`--verify --verify-only synth` → 9 合成例 C.bin 逐字节 PASS；
  `--verify --verify-only real --full` → 64x40 与 320x240 的 p0/p3/p6 全部 `C.bin-exact=OK` 且 host 量化 vs fsr4_ref exact 0 mismatch（见 §7）。
- 结果：离线 `RESULT: 5/5 PASS`（`--full --extra-seed 1`）；`--selftest` 输出 `exactconv.elf` 40496 B md5 `f6595503b719600d4713179bad27e61b`。
- `--device-plan`：打印真机 runner 命令计划（见 §7）。

## 5. 限制与未验证项

1. **真机验证覆盖**（2026-12-18 08:45）：以下均已在真机逐字节对拍通过（详见 §7）：
   - 每通道 2 个 `a00` load 后 1 个 `SYNC_TMA` 的序列（p0/p3/p6 + 合成 p0 全部通过）；
   - `bias` 用 `a00 b4=0x50` 追加在 B 窗口尾部的 T=9 load（p0 与 p3 真机 C.bin == reference_exact，0 mismatch）；
   - 4D 描述符 `P2/P3` 的 dim2 相位偏移（A 的 4 相位平面；p0/p3/p6 的 4-phase/2-phase 描述符真机全部通过）；
   - 独立乘/加（`602/00`+`602/01`）无 FMA 前递差异（真机输出与 f32sum 参考 0 mismatch，含 320x240）；
   - `SYNC_TMA` 后直接 CVT/ALU 可用（真机通过）。
2. **仍仅离线仿真验证**：
   - `broadcast` 权重模式（pitch=0，P1[0]=0）：未真机单独验证，仅作为省 buffer 的备选，默认用 replicated；
   - 奇数 C（C=7/5/9）、OC=8/64 等非真实 pass 规格组合只在 57 组随机 spec×block 指令级仿真中验证（未逐个真机）；
   - p1/p2 phase_base 非 0 的 2-phase 规格真机通过（p6b phase_base=2），P=4 且 phase_base≠0 不允许。
3. **精度**：真机 p0/p3/p6（64x40 与 320x240）设备输出 C.bin 与 `EO.reference_exact`（真 exact 语义）位相等，
   host 量化结果与 fsr4_ref 真 exact **0 mismatch** → 硬件 `602/00` 乘 + `602/01` 加表现为独立 f32 运算，
   无 Mul→Add FMA 前递差异或与参考顺序一致；内核严格按单累加器与 `(acc + ((x0*w0)+(x1*w1)))` 顺序实现，
   s8/u8 权重仅用整数→f32（不预乘 w_scale），epilogue 两次独立乘。
3. **性能**：每通道 2 load + 1 SYNC + CVT/ALU；P4 C16 的内核 body 750 词，未压缩、未双缓冲；仅正确性设计，未优化吞吐。
4. **范围**：只做单 2x2 stride2 相位卷积（k2s2，f16/s8/u8 输入与权重，f16/f32 输出，bias/post_scale）。
   p9/p11/p13 的 CT2D（interleave + 相位求和 + f16 输出）改造需在主路径验证后另做（见 §6 集成说明）。

## 6. 图编译器集成（task-15 已落地）

`tools/xmnpu_graph_compiler.py` 已集成 `exactconv` 节点（最小 hunk，其他 agent 的 `_conv_mem_check`
等改动并存；当前文件 md5 `c794f8acb85e4bf67094ce921e2fcbb7`，见
`notes/xmnpu-fsr402-exact-e2e.md` 的改动块记录）：

1. **导入**（`tools/xmnpu_graph_compiler.py:43-44`）：`import xmnpu_exactconv_ops as EO`、`import xmnpu_kernels_exactconv as KX`。
2. **`EXACT_OPS = ("exactconv",)`**（`:64`）；`_exact_spec(nd)`（`:444`）接受 `spec` dict 或平铺字段，
   缺省补全后 `ExactConvSpec(...).norm()`。
3. **`compile_graph`**（`:636-662`）：节点字段 `op="exactconv"`、`in=[A,B]`、`out`、`n_pix`、`spec`；
   可选 `elf` 默认 `exactconv.elf`。`g=EO.geometry(spec,n_pix)` 决定 buffer 大小
   （A `g["A"]["buf_bytes"]`、B `g["B"]["buf_bytes"]`、C `g["C"]["buf_bytes"]`；与 runner 实际 buffer 一致）；
   3 个 TMA 描述符取自 `EO.tma_arg_strings(spec,n_pix)`，**必须把固定名 `tma:A:/tma:B:/tma:C:`
   替换为图中实际 buffer 名**（否则 runner 会因缺 buffer 自动分配 4KB 垃圾窗口并 `StreamSync=14`）；
   加 `arg=u32:0`×3，`block=512 dispatch=g["n_blocks"] traversal=0 shared=0x20000`。
   节点 `kernel=EO.kernel_name(spec)`，边由 A/B 的生产者建立。
4. **`interpret`**（`:965-982`）：按 spec 解 A/B buffer（`EO._np_dtype`、`EO.unpack_b`），调用
   `EO.reference_exact(spec,x_planes,w_phases,bias if spec.bias else None)` 输出 f32/f16；其余节点照旧。
5. **端到端拼装**（`tools/xmnpu_fsr402_exact_e2e.py`，详见 `notes/xmnpu-fsr402-exact-e2e.md`）：
   - p0：`phase_deint_f16`（64x40）或 host `EO.pack_a`（320x240 W*C>2048）→ `exactconv` P0_SPEC →
     `elem_affine_f32`（ka=f32(1/out_scale)）→ `stock_quant_f32_i8`（scale=1,zp=0）。
   - p3：host `EO.pack_a` → `exactconv` P3_SPEC（bias=True, post_scale=in_scale, w_scale）→
     `elem_mul_f32`（b=mvec 两半 1/s）→ `stock_quant_f32_i8`（scale=1）。
   - p6：host `EO.pack_a` → `exactconv` P6_SPEC_A + P6_SPEC_B（各 2 相位，输出原始整数部分和）→
     `tile_add_f32` → `elem_affine_f32`（ka=w_scale）→ `elem_affine_f32`（a*in_scale + bias_buf*1）→
     `elem_mul_f32`（b=mvec 两半 1/s）→ `stock_quant_f32_i8`（scale=1）。
   注意 p3/p6 的输入取 `AP._exact_inputs` 的上游 pass 输出（与 exactconv 真机验证同源），未重跑整网。

## 7. 真机验证结果（2026-12-18 09:02 真 exact 版重测）

设备 root 于 08:26 恢复（KernelSU su uid=0）；08:45 首次真机（f32sum 语义版 ELF 44080 B md5 `fe035d2cca3c4529c2c354b78d89751e`）
9/9 合成 + 真实 p0/p3/p6 通过；09:02 按 task-15 修正为真 exact 后**重新生成并推送**：
`/data/local/tmp/fsr4_npu/xmnpu/exactconv.elf`（**40496 B md5 `f6595503b719600d4713179bad27e61b`**），
数据由 `test_xmnpu_exactconv.py --verify` 生成并 push；每个内核在 `flock /data/local/tmp/fsr4_npu/.devlock`
下用 `xmnpu_elf_run --block 512 --dispatch <n_blocks> --shared 0x20000 --traversal 0 --out-file C:C.bin` 运行，
先与 `EO.reference_exact`（真 exact 语义）逐字节对拍，再对结果做 host 量化与 `fsr4_ref` 真 exact（`R.run_model`）对拍。

### 7.1 实际结果（真 exact 版，2026-12-18 09:02）

1) 合成小例（`--verify --verify-only synth`）：**9/9 PASS**
   - `min_p1_32`、`min_p1_64`（MIN P=1 C=16 OC=16，1/2 blocks）：C pass (2048/4096 B)
   - `p0_32`、`p0_64`（P=4 + bias）：pass；`p0_f16out_32`（f16 输出）：pass
   - `p3_16`、`p3_64`（s8/s8 + w_scale + post_scale + bias）：pass
   - `p6a_16`、`p6b_16`（P=2 pb0/pb2，s8/s8 w_scale=0.0033484115，输出原始部分和）：pass
   - 每个案例 C.bin 逐字节等于 `EO.reference_exact`。
2) 真实 FSR4 pass（`--verify --verify-only real --full`）：**2/2 PASS**
   - `fsr4_ref_64x40_seed0.npz`：p0 device-exact vs fsr4_ref exact `0/10240`，p3 `0/5120`，p6 `0/2560`；C.bin-exact=OK
     （p0 n_pix=640, 20 blocks；p3 n_pix=160, 5 blocks（OC=32）；p6a/p6b 各 n_pix=40，5 blocks（OC=64））
   - `fsr4_ref_320x240_seed7.npz`：p0 `0/307200`（n_pix=19200, 600 blocks），p3 `0/153600`（n_pix=4800, 150 blocks），
     p6 `0/76800`（p6a/p6b 各 n_pix=1200, 150 blocks）；全部 C.bin-exact=OK
   - host 量化 p6 顺序：`v = ((p01+p23) * w_scale) * in_scale + bias`，两半乘 `1/s0|1/s1` RNE clamp。
3) 离线额外 seed 1（同分辨率随机输入）同样全部 0 mismatch；运行时间：64x40 全部约 4 s，320x240 约 13 s。
4) 设备端日志样例（p0 64x40）：`alloc A req=81920 alloc=86016 va=0x1000 init=0; alloc B req=41600 ...; alloc C req=40960 ...`，
   `midaModuleGetFunction(ExactConv_f16_wf16_p4_c16_o16_f32_biasKernel) -> 0`，`midaStreamLaunchSubgraphAsync -> 0`。

### 7.2 失败时排查顺序（本次未触发，保留备查）

本次真机直接通过，无失败；后续改动此内核时可按以下顺序排查：
① TMA 4D A 描述符相位维（G10/G16/I3 语义）；② 2-load+SYNC 序列（当前 2-load 后 1 SYNC_TMA）；
③ bias load T=9 与 x 的 T=9 是否冲突（当前通过）；④ 模板 w55/w56 前提（w55=2, w56 602/33 code 来自 v1）是否被 prologue 覆盖；
⑤ `SYNC_TMA` 后直接 CVT/ALU 是否可行（dense f16→f32 与 exactconv 均验证可行）。
回退方案（未用）：每 block 独立 A/B/C 描述符、bias 单独 `a00` 窗口（T=2 空闲）、或 host 侧拆相位+调用单相位内核。

## 8. 文件/命令索引

- `tools/xmnpu_exactconv_ops.py`：spec、body 生成、TMA 几何、参考实现、指令级仿真器、ELF 生成、`--selftest`/`--build`/`--list`/`--dump`/`--sim-pass`。
- `tools/xmnpu_kernels_exactconv.py`：6 个正式 spec、ELF 构建（`--build` 写 `artifacts/xmnpu/kernels/exactconv.elf`）、真实 pass 验证（`--sim-pass --npz <ref.npz>`）。
- `tools/test_xmnpu_exactconv.py`：离线测试套件（`--full` 追加 320x240；`--device-plan` 打印真机命令）+ 真机验证
  （`--verify [--verify-only synth|real]`，2026-12-18 新增；经 `flock .devlock` 串行，C.bin 逐字节对拍 +
  host 量化 vs fsr4_ref 真 exact；`--extra-seed` 追加离线随机输入）。
- `tools/xmnpu_fsr402_exact_e2e.py` / `tools/test_xmnpu_fsr402_exact_e2e.py`（task-15）：图编译器级
  p0/p3/p6 真 exact 端到端（离线 interpret + 真机 kgraph runner 验证）；图节点拼装与结果见
  `notes/xmnpu-fsr402-exact-e2e.md`。
- `artifacts/xmnpu/kernels/exactconv.elf`：真 exact 版 40496 B md5 `f6595503b719600d4713179bad27e61b`。
- 参考语义：`tools/xmnpu_fsr402_approx.py`（f32sum / approx 参考）、`tools/fsr4/fsr4_ref.py`（rint_s8、conv 权重加载）、
  `tools/fsr4/tests/fsr4_ref_64x40_seed0.npz`、`fsr4_ref_320x240_seed7.npz`。
- 指令/窗口背景：`notes/xmnpu-dense-cvt.md`、`notes/xmnpu-isa-tile-smem.md`、`notes/xmnpu-isa-quant.md`、`notes/xmnpu-fsr402-approx.md`。
- 构建/测试命令：
  ```
  tools/mlvenv/bin/python tools/xmnpu_kernels_exactconv.py --selftest
  tools/mlvenv/bin/python tools/xmnpu_kernels_exactconv.py --sim-pass --npz tools/fsr4/tests/fsr4_ref_64x40_seed0.npz
  tools/mlvenv/bin/python tools/xmnpu_kernels_exactconv.py --build
  tools/mlvenv/bin/python tools/test_xmnpu_exactconv.py [--full] [--device-plan]
  tools/mlvenv/bin/python tools/test_xmnpu_exactconv.py --verify --verify-only synth
  tools/mlvenv/bin/python tools/test_xmnpu_exactconv.py --verify --verify-only real --full
  ```
