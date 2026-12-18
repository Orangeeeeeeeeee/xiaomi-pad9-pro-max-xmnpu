# FSR4 4.0.2 p0/p3/p6 真 exact 端到端（kc-fsr402-exact-e2e / task-15）

> 目标：用自建 xmnpu 内核 + 图编译器把 FSR4 的 p0（f16 k2s2 conv）、p3/p6（s8 k2s2 conv + 两半
> per-channel scale 量化）从输入拼到 int8 输出，对拍 **`tools/fsr4/fsr4_ref.py` 真 exact**（不是
> `tools/xmnpu_fsr402_approx.py` 的 f32sum 诊断近似）。2026-12-18 完成：离线 12/12、真机 12/12 全 0 mismatch。

## 1. 为什么必须用真 exact 参考

- `f32sum` 只作诊断：去量化权重先乘 `w_scale`、4 相位树和；与 `fsr4_ref` 在 320x240 p6 有 3/76800
  个 1-LSB 翻转、p13 有 452/614400（见 `notes/xmnpu-fsr402-approx.md` §3）。
- 真 exact（`tools/fsr4/fsr4_ref.py`）：
  - **p0 `run_p0` = `conv2d_fp32_sequential`**：f16 输入/权重→f32；单 f32 累加器；按 `ky,kx` 顺序、
    每相位通道成对 `p=x[c0]*w[c0]+x[c0+1]*w[c0+1]`，`acc += p`；最后 `(acc+bias)*f32(1/out_scale)` RNE clamp。
  - **p3/p6 `run_fusedconv`**：`i8×i8` int32 累加得 acc → `v=(acc.astype(f32)*w_scale)*in_scale+bias`
    （两次独立 f32 乘，再 bias）→ `rint_s8(v*f32(1/s0|1/s1))`（乘 `1/s`，不是除法）。
- exactconv 内核修复（单累加器 + 严格 epilogue 顺序 + 原始 i8 权重）后，`EO.reference_exact` 与真 exact
  逐位一致（详见 `notes/xmnpu-exact-conv.md` 顶部与 §1/§7）。

## 2. 交付文件

| 文件 | 作用 |
|---|---|
| `tools/xmnpu_fsr402_exact_e2e.py` | 图 IR 拼装（`build_pass_ir`）、本地 interpret（`run_local`）、真机验证（`verify_device`）、CLI |
| `tools/test_xmnpu_fsr402_exact_e2e.py` | 测试：离线 `--local`（默认）12 项 + 真机 `--verify` 12 项；`--shape`/`--extra-seed` |
| `tools/xmnpu_graph_compiler.py` | 新增 `exactconv` 节点（见 §3）；md5 `c794f8acb85e4bf67094ce921e2fcbb7`（含并行 agent 的 `_conv_mem_check` 改动） |
| `tools/xmnpu_exactconv_ops.py` | `ExactConvSpec`、`tma_arg_strings`、`pack_a/pack_b/unpack_b`、`reference_exact`、`unpack_b` |
| `tools/xmnpu_kernels_exactconv.py` | 6 个 canonical spec、ELF 构建/回归/真机单内核对拍 |
| `artifacts/xmnpu/kernels/exactconv.elf` | 真 exact 版，40496 B，md5 `f6595503b719600d4713179bad27e61b` |
| `artifacts/xmnpu/fsr402_exacte2e/results.json` | 离线+真机结果记录（每 pass mismatch、fnv64、ELF 名等） |
| `notes/xmnpu-exact-conv.md` | 内核语义/修复/单内核对拍/§6 图编译器集成（已更新） |

ELF 依赖（设备上由 runner `--elf-dir` 加载）：`exactconv.elf`（40496 B md5 `f6595503...`）、
`elem.elf`（8968 B md5 `1b531a9c...`）、`quant.elf`（35024 B，`artifacts/xmnpu/quantraw/quant.elf`）、
`demo_add_f32_add.elf`（`artifacts/xmnpu/tile/elfs/`）、per-graph `elem_<md5>.elf`/`phase_<md5>.elf`
（由 GC/PH 在本地生成；本次出现 `elem_9d648572.elf`、`elem_e5cf7245.elf`、`phase_e3e80917.elf`）。

## 3. 图编译器 exactconv 集成（改动块）

基线备份：`/tmp/xmnpu_graph_compiler.before_exactconv.py`（集成前）。当前 `tools/xmnpu_graph_compiler.py`
（1203 行，md5 `c794f8acb85e4bf67094ce921e2fcbb7`）中本 task 的改动块：

1. **import**（`:43-44`）：`import xmnpu_exactconv_ops as EO`、`import xmnpu_kernels_exactconv as KX`。
2. **节点种类**（`:56-64` 注释 + `EXACT_OPS = ("exactconv",)`）。
3. **`_exact_spec(nd)`**（`:444-458`）：优先 `nd["spec"]` dict，其次平铺字段；默认
   `in_kind=f16,w_kind=f16,out_kind=f32,C=16,OC=16,phases=4,phase_base=0`；返回 `ExactConvSpec(...).norm()`。
4. **`compile_graph`**（`:636-662`）：
   - `spec=_exact_spec(nd)`、`n_pix=int(nd["n_pix"])`、`g=EO.geometry(spec,n_pix)`；
   - `in=[A,B]`、`out`；`add_buf` 大小 = `g["A"/"B"/"C"]["buf_bytes"]`（`EO.pack_a/pack_b` 输出正好等于
     buf_bytes；GC 对 IR 的 hex 输入 buffer 统一额外 `+4096` 字节，`emit_in_files` 按实际 size 补零后
     由 `--in-file` 载入，与 TMA 几何无关）；
   - TMA：`EO.tma_arg_strings(spec,n_pix)` 返回固定 `tma:A:/tma:B:/tma:C:`；**这里逐个替换为实际
     buffer 名**（`:648-652`），再拼 3 个 `arg=u32:0`；
   - 节点行：`elf=nd.get("elf", KX.ELF_NAME)`、`kernel=EO.kernel_name(spec)`、
     `extra="block=512 dispatch=%d traversal=0 shared=0x20000" % g["n_blocks"]`；
   - 依赖边：A/B 的生产者 → exactconv。
5. **`interpret`**（`:965-982`）：读 A/B 字节，按 `EO._np_dtype`/`EO.unpack_b` 还原，调
   `EO.reference_exact(spec,x_planes,w_phases,bias if spec.bias else None)`，输出写入 env（其余字节 0x55）。
   `_exact_spec` 会处理 `bias=False` 时 `unpack_b` 的 `bias=None`。

**集成时踩坑（已修）**：`tma_arg_strings` 固定返回 `A/B/C` 名字。第一版图里节点缓冲区叫 `A0/B0/s0`
（p0）等，导致 plan 中仍是 `tma:A:` 等；runner 找不到就自动分配 3 个 4KB 的 `A/B/C`（日志
`alloc A req=4096 ... B ... C`），kernel 读垃圾并与 8KB/TMA 几何不匹配 → 真机
`LaunchGraphAsync=0 StreamSync=14 DeviceSync=14 (~3.48s) graph run failed rc=8`。修好 buffer 名绑定后
所有真机图直接通过。因此单元测试 `check_pass` 额外断言 plan 中 exactconv 的 TMA 名等于真实图 buffer 名。

## 4. 端到端图结构（`build_pass_ir`）

输入与参考：`load_case(shape)` 调 `KX._load_model_and_inputs(npz)` 取 `(model,base,x_in,res)`；
`res[i]` 就是 `R.run_model` 的 pass i 真 exact 输出。`seed != None` 时
`x_in=R.make_input(W,H,seed); res,_,_=R.run_model(model,base,x_in,verbose=False)`。
输入数据来源与单内核真机验证一致（p0 用原图 x + 7 通道 pad 到 16；p3/p6 用
`AP._exact_inputs(p,...)` 取上游 pass 输出，即按 pass 独立端到端，不是整网链）。

### p0（f16 7→16, k2s2, 输出 f16? 不：exactconv 输出 f32 + host 量化）
```
x16 (H,W,16 f16; 7 通道 pad 0)
  -> [64x40, W*C=1024<=2048] phase_deint_f16 (H,W,C=16; 生成 phase_e3e80917.elf)  => A0
     [320x240, W*C=5120>2048] host EO.pack_a(KX._phases_of(x16,16)) hex 输入       => A0
B0 = EO.pack_b(P0_SPEC, w_ph(f16, 7通道 pad0), bias_f16, n_blocks)
  -> exactconv (P0_SPEC: f16/f16/p4/C16/OC16/f32/bias=True, 单累加器按 ky/kx→成对 c)
  -> elem_affine_f32 (ka=f32(1/out_scale), kb=0, bias=0, lo=-inf, hi=inf)
  -> stock_quant_f32_i8 (W=16, R=n_pix, scale=1.0, zp=0, scale_dtype=f32)
  == res[0] (run_p0: (acc+bias)*f32(1/out_scale) RNE clamp)
```
- `n_pix=(H//2)*(W//2)`；64x40: 640, A 81920B, B 41600B, C 40960B；320x240: 19200, 1.9MB/1.2MB 级。
- 注意 `elem_affine_f32` 输入 s0 是 f32 输出，长度 L=n_pix*16；`phase_deint_f16` 的布局正好是
  `(4,n_pix,16)` 与 exactconv A 一致。
- 64x40 `phase_deint_f16` 图内生成 ELF `phase_e3e80917.elf`（`PH.write_phase_elf` 落盘并 push）。

### p3（s8 16→32, 两半 per-channel scale）
```
A3 = host EO.pack_a(P3_SPEC, KX._phases_of(x3 s8, 16))  [4,n_pix,16]
B3 = host EO.pack_b(P3_SPEC, w_ph(s8), bias_f16, n_blocks)  [C,OC] per phase + f16 bias
  -> exactconv (P3_SPEC: s8/s8/p4/C16/OC32/f32/bias=True, post_scale=in_scale, w_scale=weights.scale)
  -> elem_mul_f32 (b=mvec3: per-oc pattern [1/s0 x16, 1/s1 x16] 平铺到 N; bias=0)
  -> stock_quant_f32_i8 (W=32, R=n_pix, scale=1.0, zp=0)
  == res[3]
```
- 半区：`inv=[f32(1/s0)]*16 + [f32(1/s1)]*16`；p3 两半各 16 个 oc（Cout=32）。`mvec3` N=ceil(L/512)*512。
- exactconv 内核 epilogue 已含 `(acc*ws)*isc + bias_f16` 两次独立乘；`elem_mul_f32` 做 `v*inv` 第二次乘
  （即 `v * (1/s)` RNE），`stock_quant` scale=1 只做 RNE + clamp（`x*1` 不改变 f32）。

### p6（s8 32→64, 两半 scale, 4 相位拆两个 2-phase 内核）
```
A6 = host EO.pack_a(P6_SPEC_A, KX._phases_of(x6,32))   # P6_SPEC_A = 2 phases (0,1)
Ba = host EO.pack_b(P6_SPEC_A, w_ph[:2], None, n_blocks_a)
Bb = host EO.pack_b(P6_SPEC_B, w_ph[2:], None, n_blocks_b)
  -> exactconv P6_SPEC_A (s8/s8/p2,pb0/C32/OC64/f32, bias=False, w_scale 仅记录) => sa (原始整数和 f32)
  -> exactconv P6_SPEC_B (s8/s8/p2,pb2/...)                                    => sb
  -> tile_add_f32 (sa+sb, demo_add_f32_add.elf; 整数和 <2^24 精确)              => sum6
  -> elem_affine_f32 #1 (ka=f32(w_scale), kb=0, bias=0)                         => ws6=(sum*ws)
  -> elem_affine_f32 #2 (a=ws6, b=bias6, ka=f32(in_scale), kb=1, bias=0)        => v6=(ws6*isc)+bias6
  -> elem_mul_f32 (b=mvec6: [1/s0]*32+[1/s1]*32 平铺; bias=0)                   => vq6
  -> stock_quant_f32_i8 (W=64, R=n_pix, scale=1.0, zp=0)
  == res[6]
```
- `bias6` 是 `R.load_bias(l,base).astype(np.float32)` 平铺到 N（前 L 个）；`mvec6` 两半各 32 个 oc。
- 两个 2-phase partial kernel 输出原始整数和（内核仅在 `phases==4 && phase_base==0` 时应用 w_scale），
  这与 `fsr4_ref` 的 int32 全相位累加完全等价。
- 为什么不用 f32sum p6：真 exact 下四相位 int32 和需先合并，再按 `((sum*ws)*isc+bias)` 顺序舍入；
  f32sum 先乘 ws 再树和会差 3/76800 元素（320x240）。

## 5. 验证结果

### 5.1 离线（host interpret vs fsr4_ref 真 exact）

`tools/mlvenv/bin/python tools/xmnpu_fsr402_exact_e2e.py --local-only --shape both [--extra-seed 1]`
以及 `tools/test_xmnpu_fsr402_exact_e2e.py`（默认 12 项）：**12/12 PASS**。

| shape | seed | p0 | p3 | p6 | 备注 |
|---|---|---|---|---|---|
| 64x40 | 0 (npz) | 0/10240 | 0/5120 | 0/2560 | p0 走 phase_deint_f16 |
| 64x40 | 1 (extra) | 0/10240 | 0/5120 | 0/2560 | |
| 320x240 | 7 (npz) | 0/307200 | 0/153600 | 0/76800 | p0 host pack_a (W*C>2048) |
| 320x240 | 1 (extra) | 0/307200 | 0/153600 | 0/76800 | |

节点链检查：p0 64x40 `phase_deint_f16->exactconv->elem_affine_f32->stock_quant_f32_i8`；
p0 320x240 `exactconv->elem_affine_f32->stock_quant_f32_i8`；
p3 `exactconv->elem_mul_f32->stock_quant_f32_i8`；
p6 `exactconv->exactconv->tile_add_f32->elem_affine_f32->elem_affine_f32->elem_mul_f32->stock_quant_f32_i8`。
`phase_elf=phase_e3e80917.elf`（p0 64x40）、`elem_elf=elem_9d648572.elf`（p0 两个 shape），
`elem_elf=elem.elf`（p3）、`elem_elf=elem_e5cf7245.elf`（p6）。

### 5.2 真机（kgraph runner，flock `.devlock`）

`tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_e2e.py --verify --shape both`：**12/12 PASS**；
设备输出逐字节等于 host interpret（`dev_vs_host=0`），与 fsr4_ref 真 exact 0 mismatch；设备目录
`/data/local/tmp/fsr4_npu/xmnpu/fsr402_exacte2e/`，runner 命令由 `verify_device` 拼装
（`../xmnpu_kgraph_run --plan plan.xkg --elf-dir ..` + `--in-file` + `--out-file`，`timeout 120`）。

| shape | seed | p0 fnv64 | p3 fnv64 | p6 fnv64 |
|---|---|---|---|---|
| 64x40 | 0 | `8664452f5d5bef0c` | `8ec1f7883c2bc4e3` | `a5a1a04c75e52a31` |
| 64x40 | 1 | `071cd055445c380d` | `d800ed2a4f6a2381` | `214c3d4091701812` |
| 320x240 | 7 | `34d8fb201e44ca4d` | `aff7abfad317e49f` | `07f6b158ba5f7b90` |
| 320x240 | 1 | `63e2420910a40dcd` | `ed088746b446336e` | `b21fb10d49646e35` |

全部 `vs_ref=0/total`、`dev_vs_host_bytes=0`（fnv64 见上）；日志见 `/tmp/xmnpu_fsr402_exact_e2e/<tag>/device.log`。

## 6. 命令

```bash
# 离线（图编译器 interpret 对拍真 exact；含 extra seed）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_e2e.py
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_e2e.py --shape 64x40
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_e2e.py --shape both --extra-seed 1

# 真机（flock .devlock；需要 adb + root）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_e2e.py --verify --shape both
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_e2e.py --verify --shape 64x40 --extra-seed 1

# 生成/检查 plan 与运行数据（不上设备）
tools/mlvenv/bin/python tools/xmnpu_fsr402_exact_e2e.py --local-only --shape both
# 精确单内核回归（真 exact 参考）
tools/mlvenv/bin/python tools/test_xmnpu_exactconv.py
tools/mlvenv/bin/python tools/test_xmnpu_exactconv.py --verify --verify-only real --full
```

## 7. 限制与后续

1. **相位输入**：p0 64x40 用自建 `phase_deint_f16`；p0 320x240 因 `W*C=5120>2048`（8KB TMA 窗口）
   用 host `EO.pack_a` 预打包；p3/p6 输入为 s8，当前 `phase` 内核仅 f16，仍用 host `EO.pack_a` 分段。
2. **p6 输入/权重 buffer**：`A6` 是 `pack_a(P6_SPEC_A, ...)`（4 相位平面完整打包，B 只取 2 相位），
   即 A 的 4 相位描述符在 2-phase 内核中只读相位 0..1/2..3（见 exactconv 几何）；B 分 `Ba/Bb`。
3. **p3/p6 图输入取上游 pass 输出**：这是单 pass 端到端验证；整网 e2e 需要把上一 pass 的输出字节
   作为下一 pass 输入（或改用共享 buffer 节点），待 lead 统一整网链时处理。
4. **bias6/mvec 由 host 平铺**（hex 输入），不是设备内 broadcast；`bias` 使用 f16→f32 精确值，与真 exact
   `load_bias`（f32 后）一致。
5. **性能**：图节点 correctness-first；p6 两个 partial kernel 未合并；未做多块流水/双缓冲。
6. 图编译器是共享文件，其他 agent（kc-elem task-13、kc-conv task-16）仍在并行修改；本 task 改动仅为
   上述 5 个 exactconv 块，合并时以 `EXACT_OPS`/`_exact_spec`/`exactconv` 分支为准（`/tmp` 备份供 diff）。
