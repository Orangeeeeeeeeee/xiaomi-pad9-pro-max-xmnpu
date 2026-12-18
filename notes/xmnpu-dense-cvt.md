# xmnpu 稠密转换 (dense CVT) 与 stock dense quant 接线

日期：2026-12-18（kc-dense-cvt，Round 7；task-16 增补 `dense_f32_f16`）
状态：**交付完成** — 6 个自研 512-lane tile 稠密转换内核（含 `dense_f32_f16`）+
stock Quant_*_Gen 9 参图节点；`tools/test_xmnpu_dense_cvt.py` 真机 **30/30 PASS**；
既有 6 个回归全部通过。

## 0. 交付物与命令

| 文件 | 内容 |
|---|---|
| `tools/xmnpu_kernels_dense.py` | 6 个稠密转换内核（DemoAdd 112-word 模板 + 自研 body，含 `DenseF32ToF16Kernel` 744/0c RNE），`build_elf` → `artifacts/xmnpu/kernels/dense_cvt.elf` |
| `tools/xmnpu_dense.py` | `DENSE_CVT_OPS`（canonical + `dense_cvt_*`/`dense_s8_*` 别名）、几何解析、args/extra、纯 python 参考 `dense_ref` |
| `tools/xmnpu_graph_compiler.py` | 新增 `dense_*` 节点分支；新增 `stock_quant_<in>_<out>`（8 种）节点与 `interpret` 参考（调用 kc-conv `quant_ref`） |
| `tools/test_xmnpu_dense_cvt.py` | CPU selftest + 真机全 buffer 对拍（20 dense + 8 stock quant + 2 链 = 30 例；含 f32→f16 6 例） |
| `artifacts/xmnpu/kernels/dense_cvt.elf` | 9200 B，md5 `4856593d0e149a38ab519310b348a76a`（6 内核，128B 对齐；task-16 重构建） |
| `artifacts/xmnpu/quantraw/quant.elf` | kc-conv 交付的 stock quant ELF（16 个 `Quant_*_Gen` 内核，35024 B） |

```bash
# 静态/CPU
tools/mlvenv/bin/python tools/xmnpu_kernels_dense.py --selftest
tools/mlvenv/bin/python tools/test_xmnpu_dense_cvt.py --selftest   # 或 --local-only
# 真机（自动持设备锁；见 §7）
tools/mlvenv/bin/python tools/test_xmnpu_dense_cvt.py --verify [--only SUBSTR]
```

## 1. 结论摘要

1. **TMA tile 不会按 fmt 自动 widen/narrow 成 32-bit lanes**。`fmt` of TMA 描述符
   只选传输元素宽度；数据在 tile 窗口中的 lane 排布由 **窗口配置**（`602/33`
   生成 + `702/02 rK` dtype 码）控制：
   - dtype 码 0 (u8) → 512 lane，每 lane 低 8 位 = 1 个字节（dense）；
   - dtype 码 1 (f16) → 512 lane，每 lane 低 16 位 = 1 个 f16（dense）；
   - dtype 码 2 (f32) → 512 lane，每 lane 32 位 = 1 个 f32（dense）。
   同一 f16 buffer 用 f32 窗口读（fmt3 desc）会变成 **packed pairs**
   （lane i = `f16[2i] | f16[2i+1]<<16`），仅转换低 16 位则只剩偶数元素
   （probe6/27/52 实测）。
2. 因此稠密转换无需 TMA 扩宽：用**与输入等宽的窗口** load 成 dense lanes →
   在 lane 上用 `758` 系列 CVT → 用与输出等宽的窗口 store。关键坑是**输出
   store 的偏移 vreg 必须按输出元素宽度重新生成**（`602/33` 的 ramp 或
   `602/14` 自加倍增）+ 基址 `0x4000`。
3. **自研的 6 个稠密内核**真机全字节对拍通过（含 ±0/subnormal/±inf/65504/0.1、
   R=1/2/4 多 block、u8/s8→f16→f32 链、f32→f16 512/300/1024/sha/specials + f32→f16→f32 链）。
   `dense_f32_f16` 用 `744/0c`（f32→f16 低 16 位，RNE；真机与 numpy `astype('<f2')`
   逐字节一致，`test_xmnpu_dense_cvt.py --verify --only f32_f16` 6/6 PASS）。
   关键 602/33 语义修正：`602/33` **不是**按键值重新生成 ramp，而是把 v0 当前值
   按 v1 的 dtype code 左移（v0 prologue 为 lane index i）：code1 → 2i（f16 store
   偏移）、再移一次 → 4i（f32 load 偏移）；body 先把 2i 存 v3（`602/33` + `602/31`
   复制），load/cvt 后用 `602/30`（&0）+ `602/31`（OR v3）恢复 2i，再 +0x4000 存 f16。
4. **f32→i8 dense 算术已通**（scale/bias/RNE/clamp 512/512 对拍通过）但 **1 字节
   dense store 未解**：`a20 b4=30 b3=1` 在 DemoAdd 模板下仍按 4i 偏移写入
   staging（只写 C[4i]，稀疏）。故 f32→s8 以及 f16→s8/u8/i16 直接复用 kc-conv
   的 stock `Quant_*_Gen` 内核（9 参、非 tile/SIMT），并已接成图节点
   `stock_quant_<in>_<out>`（真机 10 例 PASS，含两条混合链）。
5. 回归（改图编译器后复跑真机）：`test_xmnpu_conv_graph.py` 12/12、
   `test_xmnpu_gather_graph.py` 8/8、`test_xmnpu_onnx_gather.py` 12/12、
   `test_xmnpu_onnx_qconv.py` 19/19、`test_xmnpu_onnx_conv.py` 9/9、
   `test_xmnpu_onnx_groupconv.py` 8/8，全部 PASS。

## 2. 指令/窗口语义（真机确认，供后续内核使用）

### 2.1 窗口与 TMA

- `a00`（TMA→vreg）与 `a20`（vreg→TMA）的 `T = low[15:12]` 是**偏移 vreg 索引**；
  偏移值由 vreg 提供（T=0 用 v0）。
- 窗口宽度的两条线索必须一致：`602/33` 的 dtype 码（0/1/2）决定 512 lane 的
  窗口元素宽度；`a00`/`a20` 的 `b4/b3` 决定访问字节宽度：
  - f32：`a00/a20 b4=0x00, b3=4`（`word` 低字节 `0x04100000` 带 T=0，或
    `0x04100000 | T<<12`）；TMA fmt3。
  - f16：`b4=0x50, b3=2`，low 形式 `0x02100000`；TMA fmt2。
  - u8/s8：`b4=0x30, b3=1`，low 形式 `0x01100000`；TMA fmt1。
- 偏移 ramp：`602/33 dst=reg(0) srcA=0 mode=1 low=(code_vreg<<12)|0x100`，
  `code = MOVEI_V(code_vreg, 0|1|2)` →
  - code 0 → `[0,1,2,...,511]`；code 1 → `[0,2,4,...,1022]`；code 2 → `[0,4,8,...,2044]`。
  注意 `602/33` 只写 dst=v0 的 per-lane ramp（**不是**标量）；且 v0 被 load
  `a00 T=0` 用，重生成后要重算基址。
- 基址 `0x4000`：store staging 基址（`movi_v(k,0x4000)` 后 `602/14` 加到 v0）。
  load 侧 T=0 直接用 ramp 无基址。load/store 两侧地址公式不对称是模板约定。
- TMA 同步必须用专用 SYNC：
  - load 后：`A.word(0xD60, 0x01, 0, reg=0, b5l=4)`（`SYNC_TMA`）
  - store 前：`A.word(0xD60, 0x01, 0, reg=0, b5l=7)`（`SYNC7`）
  - 结尾：`A.word(0xD60, 0x02, 0, reg=0, b5l=3)`（`SYNC3`）
  - **不能**用 `A.sync()`（`b5l=1`）代替 `SYNC_TMA`；probe55/56 证明会把结果
    存成输入原值/全零（`A.sync()` 仅用于 CVT 后的普通同步）。
- `602/14` (mode=1, low `0x1100`) = per-lane vadd：`v0 += v1` / 自加 `v0 += v0`
  （low `0x0100`）。`602/31` = per-lane **OR**，`602/30` = per-lane **AND**。
  - 复制 vreg 的可靠方式：先 `movi_v(dst,0)` 清零，再 `602/31 dst = dst | src`
    （如 low `0x1102` reg=2：v2=v2|v1）。
  - **`512/00`（vreg move）会丢 31 个 lane**（坏 lane 模式 13,14,45,46,…；
    probe48 证实），且 `524/00` 也异常；不要用。
- CVT 指令（已验证）：
  - `758/02 rK low=0x100|src`：f16（低16位）→ f32（32 位 lane）
  - `758/08`：u8→f32；`758/09`：s8→f32
  - `744/0c`：f32→f16（RNE，写低16位；配套 f16 窗口 store 高16位不参与）
  - `756/0c`：f32→s32（RNE）；`702/0a`：f32 ABS；`700/0a`：f16 ABS
  - `702/01 rK low=0x100/0x101`：直接生成 4i / i ramp（无 load 时可用；
    `0x102/0x103` 行为不可靠；probe62）
- 寄存器/元数据陷阱：
  - `k_abi.vreg` 必须 ≥16（用到 v0..v2 以外时；模板的 `vreg=3` 下任何 v3
    访问 → `StreamSync=14`）。本模块 `make_abi(32, 16, 128, control_raw=0x2630,
    mode_raw=0x18)`，`.k_info` = `struct.pack('<III',0,0,7)`（与 stock
    DemoAdd 一致），`.k_arg` = `make_arg_raw([0x300,0x302,0x304,0x206,0x207,0x208])`。
  - `movi_v(0, const)` 在 load 之后**不会**覆盖 v0（被 load 结果赢）；常量内核
    要改 `COPY.replace_load`（前期 ALU 内核结论，同样适用）。
  - 窗口配置写入 vreg 后不要用 `512/00` 搬移；直接用 `602/31`+清零复制。
- 模板布局（`elf22_DemoAddKernel.elf`，112 words / 896 B）：
  - words 0..54：TMA 描述符/参数/TMA 配置 prologue
  - words 55..67：循环体（本模块替换为 12–14 words）；word 68 = `d4c/06` 循环回跳
  - words 69..96：epilogue（含 C(3rd TMA) 描述符处理）；word 97 = `EXIT`
  - words 98..111：NOP 填充；末尾不足 128B 对齐补 `NOP`（16 word 对齐）
  - 分支 `d44/d4c` 是 PC 相对立即数：插入/删除 body word 后 epilogue 整体移动，
    word 12/72 的立即数无需改（已真机验证）。
  - TMA 参数：3 个 64B 描述符（A=0、B=1、C=2，各 2 个 8B 槽）+ 3 个 u32（可传 0）；
    单 tile 模板 `p1={W,1,1}, p2={W,R,1,1}, p3={W,1,1,1}`、`W=512`、
    `block=512 dispatch=R shared=0x20000 traversal=0`；`traversal` 在 dense
    节点必须 0（tile 模板约定）。

## 3. 自研内核（dense_cvt.elf，6 个，全真机 PASS）

`DenseF16ToF32Kernel`（14 word body；probe52 t52d 配方）：
```
movi_v(1, 1); 602/33 0x1100 reg0            # v0 = [0,2,4,...]
a00 50/02 r1 low=0x02100000 b5l=0           # load A(f16) dense -> v1
SYNC_TMA
movi_v(2, 0); 602/31 0x1102 reg2            # v2 = 0 | v1
602/14 0x0100 reg0                          # v0 = 2i + 2i = 4i
758/02 0x0102 reg2                          # v2 = f32(v2)
movi_v(1, 0x4000); 602/14 0x1100 reg0       # v0 = 4i + 0x4000
nop
a20 00/04 r2 low=0x04100000 b5l=0           # store C(f32) <- v2
SYNC7; SYNC3
```
`DenseS8ToF32Kernel` / `DenseU8ToF32Kernel`（13 word；758/09 s8、758/08 u8）：
```
movi_v(1, 0); 602/33 0x1100 reg0            # v0 = [0,1,2,...]
a00 30/01 r1 low=0x01100000 b5l=0           # load A(1B) dense -> v1
SYNC_TMA
758/09|08 0x0101 reg1                       # v1 = f32(s8/u8) in place
A.sync()
602/14 0x0100 reg0 × 2                      # v0 = 2i -> 4i
movi_v(2, 0x4000); 602/14 0x2100 reg0       # v0 = 4i + 0x4000
a20 00/04 r1 low=0x04100000 b5l=0
SYNC7; SYNC3
```
`DenseS8ToF16Kernel` / `DenseU8ToF16Kernel`（12 word；758/09|08 → 744/0c）：
```
movi_v(1, 0); 602/33 0x1100 reg0            # v0 = i
a00 30/01 r1 low=0x01100000 b5l=0
SYNC_TMA
758/09|08 0x0101 reg1                       # v1 = f32(x)
744/0c 0x0101 reg1                          # v1 = f16(f32) low16
A.sync()
602/14 0x0100 reg0                          # v0 = 2i
movi_v(2, 0x4000); 602/14 0x2100 reg0       # v0 = 2i + 0x4000
a20 50/02 r1 low=0x02100000 b5l=0           # store C(f16)
SYNC7; SYNC3
```
`DenseF32ToF16Kernel`（task-16 新增；f32 tile → `744/0c` RNE → f16 store）：
```
movi_v(1, 1); 602/33 0x1100 reg0            # v0 = 2i（f16 store 偏移；v0 prologue 为 i）
movi_v(3, 0); A.sync()
602/31 0x0103 reg3                          # v3 = v0 = 2i（保存 ramp）
movi_v(1, 1); A.sync()
602/33 0x1100 reg0                          # v0 = 4i（f32 load 偏移）
a00 00/00 r1 low=0x04100000 b5l=0           # TMA load A(f32) -> v1
SYNC_TMA
744/0c 0x0101 reg1                          # v1 = f16(f32) low16 (RNE)
A.sync(); movi_v(2, 0); A.sync()
602/30 0x2100 reg0                          # v0 = v0 & 0 = 0
602/31 0x3100 reg0                          # v0 = 0 | v3 = 2i
movi_v(2, 0x4000); A.sync()
602/14 0x2100 reg0                          # v0 = 2i + 0x4000
a20 50/02 r1 low=0x02100000 b5l=0           # store C(f16)
SYNC7; SYNC3
```
真机语义（探针 /tmp/pfprobe 等）：`602/33` 是把 v0 当前值按 v1 的 dtype code 左移；
code0→i（1B）、code1→2i（f16）、code2→4i（f32）。注意它与 `movi_v(1,0); 602/33`
组合时才得到「ramp (i << code)」；不是按键重新生成。

模块 API：`KERNELS`、`KERNEL_ORDER`、`kernel_words(name)`、`kernel_text(name)`、
`build_elf_bytes()`、`write_elf()`、`--selftest`、`--build`、`--dump NAME`。
首次真机结果（修复 `add_single` 元素数 bug 后）：
`test_xmnpu_dense_cvt.py --verify` → **RESULT 14/14**（随后扩到 24/24；task-16
加 `dense_f32_f16` 后 **30/30**，见 §6）。

## 4. 图编译器接线：dense_* 节点

`xmnpu_dense.py`：
- canonical op：
  `dense_f16_f32`→DenseF16ToF32Kernel、`dense_i8_f32`/`dense_s8_f32`→DenseS8ToF32Kernel、
  `dense_u8_f32`→DenseU8ToF32Kernel、`dense_i8_f16`/`dense_s8_f16`→DenseS8ToF16Kernel、
  `dense_u8_f16`→DenseU8ToF16Kernel、`dense_f32_f16`→DenseF32ToF16Kernel
  （另接受 `dense_cvt_<rest>` 别名）。`dense_f32_f16` 由 task-16 接入
  （in_fmt=3 f32 / out_fmt=2 f16；其余节点语义同 generic dense 分支）。
- IR 节点：`{"op": "dense_f16_f32", "in": ["x"], "out": "y", "len": 512}`。
  `len` 为元素数，`R=ceil(len/512)`, `N=R*512`；最后一行超出部分输入按 0 处理，
  输出完整 N 元素；buffer 大小 in `N*in_elem`、out `N*out_elem`（图编译器再兜底
  `max(4096, ...)`，尾字节 0x55）。
- 三个 TMA 描述符：`A=in`(gid0) / `B=out__b`(dummy 同宽同 fmt，gid1，zero) /
  `C=out`(gid2)；`p1=512,1,1 p2=512,R,1,1 p3=512,1,1,1`；
  `block=512 dispatch=R traversal=0 shared=0x20000`；3 个 `u32:0`。
- `interpret()` 对 dense 节点用 `DN.dense_ref` 逐字节参考（纯 python 与 numpy
  对拍通过）。

## 5. 图编译器接线：stock_quant_* 节点（kc-conv 内核）

stock `Quant_*_Gen` 内核（`artifacts/xmnpu/quantraw/quant.elf`，16 个：in
f16/f32 × scale f16/f32 × out i8/u8/i16/u16）由 kc-conv 交付（见
`tools/xmnpu_quant_stock_ops.py` 与其 notes/xmnpu-quantraw.md），本任务按 lead
Round 7 指示接入图编译器（改前已报备，改后通知 lead/kc-conv）。

- 新增 `OPS` 条目 8 个：`stock_quant_<in>_<out>`，`in ∈ f16/f32`，
  `out ∈ i8/u8/i16/u16`，`elf="quant.elf"`，`kind="length"`，默认
  kernel `Quant_In{__half|float}_Scale{__half|float}_Out{int8_t|uint8_t|int16_t|uint16_t}_Gen`
  （scale dtype 默认=in dtype；节点可用 `scale_dtype` 覆盖为 f16/f32，ELF 内
  16 个内核齐全）。
- 节点字段：
  - `in`: `[x]`，`out`: `y`
  - 形状（`len`/`W`/`R`，**必须精确 W*R == len，无 padding**）：
    - 只给 `len`：`len<=1024` → `W=len,R=1`；否则要求 `len%512==0` → `W=512,R=len/512`
    - 给 `W`：`len%W==0` → `R=len/W`（只给 `W` 时 R 默认 1；`W,R` 都给时可省略 len）
    - 给 `R` + `len`：`W=len/R`
    - `W>1024` 拒绝（xnnl 测试范围 W≤1024）
  - `scale=`（float，默认 1.0）、`zp=`（int，默认 0）、`scale_dtype=`（可选）
  - 可选 `block`、`rows_per_block`、`shared`（默认 0x20000）、`traversal`（默认 2）、`elf`
- 自动生成 2 个内部缓冲并 init 为 hex（plan 降级为 `in`，测试
  `emit_in_files` 自动写 `--in-file`）：
  `y__scale`、`y__zp`（256B，`SQ.make_scale_zp` 用 scale_dtype/out_dtype 打包第一元素）。
- 9 参数（与 kc-conv 实测完全一致）：
  - p0 = `tma:out:<out_fmt>:2:W,R,1:W,R,1,1:W,1,1,1`（out fmt: i8/u8→1, i16/u16→2）
  - p1 = `tma:in:<in_fmt>:1:W,R,1:W,R,1,1:W,1,1,1`（in fmt: f16→2, f32→3）
  - p2=0, p3=rows_per_block, p4=W, p5=0, p6=R
  - p7=`va:y__scale`, p8=`va:y__zp`
  - 几何：`rpb=min(R,8)`, `block=32`（`SQ.geometry`；block 32*rpb 在 W>32 出错、
    rpb>8 损坏），`dispatch=grid=ceil(R/rpb)`；
    extra = `block=32,1,1 dispatch=D,1,1 grid=D,1,1 shared=0x20000 interleave=1
    traversal=2 subgrid=0 gridid=0`
- `interpret()`：`SQ.quant_ref(x, scale, zp, out_dtype, in_dtype, scale_dtype)`：
  `sat_out(rne(float32(x) * float32(1.0f/float32(scale))) + zp)`（先窄化 scale 到
  scale_dtype，再 f32 倒数乘法；**不是除法**；RNE ties-to-even；clamp 到 out 范围）。
- 测试（`tools/test_xmnpu_dense_cvt.py --verify`，共 10 例）：
  - 单节点 8：`sq_f16_i8_512`、`sq_f16_i8_W8R4` (W=8,R=4,scale .37,zp -5)、
    `sq_f16_u8_300` (len=300)、`sq_f16_i16_W8R8`、`sq_f16_u8_f32scale_256`
    (scale_dtype=f32)、`sq_f32_i8_512`、`sq_f32_u16_W16R2`、`sq_f16_i8_sha`。
  - 链 2：`stock_quant_f16_i8 → dense_s8_f32`（mid、y 两输出都比）；
    `dense_f16_f32 → stock_quant_f32_i8`（mid、y 两输出都比）。
  - 全部真机逐字节 PASS（含输出 buffer 4096B 尾部 0x55）。
  - 注意：f16 测试输入避免 ±inf（`quant_ref` 的 numpy int64 cast 与设备饱和行为
    在 inf 上不同；有限值 0 差异）。

## 6. 测试与真机结果

- `tools/test_xmnpu_dense_cvt.py --verify`：**RESULT 30/30**（task-16，
  2026-12-18 09:13；`--only f32_f16` 6/6 PASS）
  - dense 20 例：原 14 例 + f32→f16 512/300/1024/sha/specials + f32→f16→f32 链；
    全字节 PASS。
  - stock quant 10 例：见 §5；全字节 PASS。
- 此前基线：`--verify` **RESULT 24/24**（2026-12-18 03:02）
  - dense 14 例：f16→f32 512/300/1024（含特殊值）、s8/u8→f32 512/300/2048/alias、
    s8/u8→f16 512/1024/sha、u8→f16→f32 链、s8→f16→f32 链；全字节 PASS
    （4096/8192 B）。
  - stock quant 10 例：见 §5；全字节 PASS。
- 既有回归（真机，持锁）：conv_graph 12/12、gather_graph 8/8、onnx_gather 12/12、
  onnx_qconv 19/19、onnx_conv 9/9、onnx_groupconv 8/8。全 PASS。
- 设备：`adb -s 192.168.233.158:5555`；运行目录
  `/data/local/tmp/fsr4_npu/xmnpu/densecvt`（推 `xmnpu_kgraph_run`、
  `dense_cvt.elf`、`quant.elf`）；锁
  `/data/local/tmp/fsr4_npu/.devlock`（`su -c "{ flock -x 0; cd ...; timeout 20
  ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. ...; } 0< .devlock"`）。

## 7. 未解问题 / 限制

1. **f32→s8 dense 1 字节 store 未解**：算术链（v0 4i ramp → `a00` f32 load →
   `602/00` mul → `756/0c` RNE → `602/14` +bias → `602/1d/1f` clamp → f32 store）
   真机 512/512 正确（probe58 arith_store_f32）；但把 store 换成 `a20 b4=30 b3=1`
   并试图重生成 1B 偏移（`602/33` code0、`702/01 low=0x101`、`602/31` 复制等）
   后仍按原 4i 偏移写入 staging（只得到 1/4 数据或乱序）。可能原因：store 需
   另一窗口槽（stock quant 用 T=7 与独立寄存器配置 T=4/T=7）；未继续追，因为
   kc-conv stock `Quant_*_Gen` 已覆盖 f32/f16→i8/u8/i16/u16（含 per-tensor
   scale/bias/zp）且已接入图编译器。
2. TMA 描述符 fmt 与窗口 config 不一致时：fmt 本身只影响描述符（`fmt 4..7`
   → StreamSync=14）；`fmt 0..3` 可跑但数据布局由窗口 config 决定。
3. dense tile 内核固定 512-lane tile、R=ceil(len/512) 补齐；尾部输入超出 len 的
   部分必须为 0（dummy 缓冲同理）。dense 内核输入/输出 buffer 大小按 N 元素；
   4096 以下缓冲由图编译器抬高到 4096（尾 0x55）。
4. stock quant 节点 W 限制（xnnl 测试 8..1024）、R 无硬限但 rows_per_block≤8、
   block 固定 32；`scale` 为 per-tensor 标量 f16/f32；±inf 行为与 numpy 参考在
   设备饱和上不一致（避免）。
5. `xmnpu_kernels_dense.py` 仅使用 DemoAdd 模板的一个 TMA tile/block；多块并行
   用 `dispatch=R` 的多行 tile（TMA p2 的 R 行）；更大吞吐未测。

## 8. 关键探针索引（artifacts/xmnpu/densecvt/）

- `probe4..7.py`：窗口 dtype 码 / CVT 族扫描（packed pairs 结论）
- `probe50..64.py`：位移/OR/AND/ramp/同步/模板修正与 5 个内核配方发现
  （probe52 t52d=f16→f32、probe57 同步、probe58 算术、probe64 s8/u8→f16/f32）
- `harness.py`：真机单 ELF 跑测小工具（push/flock/out-file）
- `probe10..76` 其余脚本为失败排查记录；结论以本 notes 与最终 kernels 为准。

## 9. 变更记录

- 2026-12-18 03:02：完成 stock_quant_* 节点接入 + 24/24 真机 PASS；写本 notes。
- 2026-12-18 09:13（task-16）：新增 `DenseF32ToF16Kernel`/`dense_f32_f16`（744/0c
  RNE；602/33 = v0 << code 语义修正），`dense_cvt.elf` 9200 B（md5
  `4856593d0e149a38ab519310b348a76a`），dense 测试 30/30 真机 PASS；用于 FSR4 p13
  的 f16 最终 epilogue（见 `notes/xmnpu-fsr402-ct2d-e2e.md` §9）。
