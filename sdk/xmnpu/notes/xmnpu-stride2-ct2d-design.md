# FSR4 4.0.2 stride2 卷积 / ConvTranspose2x2：相位拆解、stock 能力结论与交错写回设计

日期：2026-12-17；任务：task-2（kc-stride2，owner kc-conv）。
范围：FSR4 4.0.2（`tools/fsr4/model.json`，`fsr4_model_v07_i8_balanced`）的
pass 0/3/6（2x2 stride2 下采样卷积）与 pass 9/11/13（2x2 stride2 ConvTranspose2D
上采样 + skip/量化）。结论均来自静态反汇编、离线 numpy/图编译器仿真和真机
（192.168.233.158:5555）小规模探针；未改任何系统分区或既有文件。

相关文件：
- `notes/xmnpu-conv-feasibility.md`：stock convSplitHW 20 参 ABI、权重/偏置/scale
  重排格式、自研 tile 卷积的能力边界与映射估算（本文只引用其结论，不重复推导）。
- `notes/xmnpu-dwconv-raw.md`、`notes/xmnpu-gather-raw.md`：dwconv/raw conv/gather
  真机 ABI 与验证记录。
- `tools/xmnpu_fsr402_stride2.py`：6 个 pass 的相位拆解离线验证（对 npz 参考）。
- `tools/xmnpu_fsr402_p0_probe.py`：p0 全 stock 算子端到端原型（gather+4×f16
  conv+tile_add，量化在 host）。
- `tools/xmnpu_fsr402_ct2d_interleave_probe.py`：CT2D 单 gather 交错写回置换探针
  （离线 `GC.interpret` + 真机 `gatherInt8TmaSt`）。
- `tools/fsr4/fsr4_ref.py`：逐 pass 参考实现与权重加载。
- `tools/xmnpu_graph_compiler.py`、`tools/xmnpu_kgraph_run.cpp`、`tools/xmnpu_kernels_tile.py`、
  `tools/kernel_abi.py`：图编译器/runner/TMA 描述符构造/内核 ABI 解码工具。

---

## 0. 结论摘要

1. **配置核对**：p0/p3/p6 是标准 2x2 stride2、pad 0 的 NHWC 卷积
   （输出 `H/2 × W/2`）；p9/p11/p13 都是 FasterNet/ConvNeXt block 之后接
   2x2 stride2 ConvTranspose2D（每个输入像素产出 2x2 输出相位）+ skip 加法 +
   输出量化（p13 为 fp16 输出）。精确 shape/dtype/scale/权重布局见 §1。
2. **数学拆解（离线精确）**：
   - stride2 卷积 = 4 个输入相位的 1x1 卷积之和
     `out[i,j,f] = Σ_{ky,kx} conv1x1(in[2i+ky, 2j+kx, :], W[f,ky,kx,:])`。
     p3/p6 的 int32 相位和与 npz 参考 **0/5120、0/2560 差异（完全精确）**；
     p0 用 4×1x1 f32 相位和再量化 == npz pass00 **0/10240 差异**；
     f32 相位累加顺序差 ≤4.77e-7（int8 tie 翻转 0/10240）。
   - CT2D 2x = 4 个相位 1x1 卷积各占一个输出位置：
     `out[2i+py, 2j+px, f] = conv1x1(in[i,j,:], W[f,py,px,:])`。
     p9/p11/p13 的“4 相位交错 == conv2d_transpose_int32 / npz 参考”均精确
     （0/5120、0/10240、bit-exact 0/20480）。
3. **stock 路线不能直接做 stride2**：
   - `xnnlConvCreateGraph`（0x58ba2c）直接拒绝 stride>1 / dilation>1 / group>1 /
     非方核；convSplitHW 20 参 ABI 没有 stride/采样字段（详见
     `notes/xmnpu-conv-feasibility.md` §2）。
   - TMA 64B 描述符只有 dims（P1/P2/P3）、没有任意 byte stride 字段，只能做连续
     tile load/store，**不能靠 TMA 做 stride2 或 im2col**（结论见 §3）。
   - stock **gather** 内核（`elf30_gatherFloat.elf`，已接入图编译器并真机 PASS）
     是唯一可用的任意索引搬运原语：可用于输入相位抽取（stride2 前处理）和 CT2D
     输出相位交错写回。
4. **真机限制（本次新发现）**：
   - gather 节点 `thdblk={32,K,1}`：`K=16/32/64` 真机 PASS；**`K=128` 真机失败**
     （block=32×128，Launch 后 StreamSync/DeviceSync 非 0、rc=8）。即单 gather 能
     做的置换最多 K≤64 个切片；CT2D 单 gather 交错（K=2*W2）因此只适用于
     **W2 ≤ 32**（精确覆盖 64×40 测试形状 W2=32；320×240 的 W2=120、1080p 的
     W2=960 均超限，需要自研写回内核/分块）。
   - runner 对 plan 里所有带 hex/idx 初始化的 buffer 都必须用 `--in-file` 传入；
     漏传时不会报错，而是按默认 0x55 pattern 填充 → gather 索引越界 → 设备端
     rc=8/14 失败。这不是 gather K 限制（曾因此误判 K=32/64 失败）。
5. **p0 端到端原型（全 stock 算子）**：7 个 gather（通道 7→16 pad + 行/列相位抽取）
   + 4 个 f16 1x1 convSplitHW（C=16,OC=16）+ 3 个 tile_add_f16 求和 + host 量化，
   已在真机 64×40 跑通：`device sum + host quant vs npz pass00 = 129/10240
   mismatch, maxerr=1`（离线 f16 仿真 128/10240；320×240 仿真 4395/307200≈1.43%）。
   误差来自 **f16 conv 输出被舍入为 f16** 后再逐级 f16 相加，不是数据流/布局错误。
   要逐字节一致必须用自研内核做 **f32 累加 + 单次量化**（或 f32 中间态），
   stock f16 四相位路线只能做到 ~1% 像素差 1 LSB。
6. **建议路线**：
   - 原型/验证：沿用 stock 路线（gather 相位抽取 + 1x1 conv + 求和/交错）已证明
     数学正确、可上真机；p3/p6/p9/p11/p13 的 epilogue（int32→f32 乘 scale + bias +
     skip + 分组量化）需要 **kc-asm 稠密 cvt/quant 内核**（依赖 task-1）或自研融合
     内核；p0 要精确需自研 f32 累加内核。
   - 生产/精确：自研一个“相位卷积 + f32/int32 累加 + epilogue +（CT2D）交错写回”
     的 tiled 内核；最小可行子集与缺口见 §5（引用
     `notes/xmnpu-conv-feasibility.md` §3 的结论与估算）。

---

## 1. 配置核对（来自 `tools/fsr4/model.json`，参考 shape 以 64×40 npz 为真机/离线测试）

FSR4 4.0.2 全分辨率 1920×1080；张量布局 NHWC（HWC order，逻辑 `[W,H,C]`，
`byte_strides=[C, W*C, 1]`；i8/f16 无对齐填充，p0 输入除外：7 通道按 8 通道
storage 存放，byte_strides=[16, 30720, 2]）。以下 shape 写成 `(H, W, C)`。

| pass | 名称 / op | 输入 | 输出 | 权重文件与布局 | scale / 公式 |
|---|---|---|---|---|---|
| 0 | encoder1.DownscaleStridedConv2x2 / `conv2d_k2s2b_fp16` | f16 (1080,1920,7) 逻辑 C=7，storage C=8；64×40 时 (40,64,7) | i8 (540,960,16) | `p00_weights.bin` f16 1024B = [cout=16][ky=2][kx=2][cin_storage=8]（逻辑 cin 0..6，ch7 不参与），`p00_bias.bin` f16[16] | out_scale=0.012475206516683102；`y=round((Σ_{ky,kx,c<7} x*W + bias) / out_scale)` clamp s8（HLSL round ties-to-even） |
| 3 | encoder2.DownscaleStridedConv2x2 / `conv2d_k2s2b_quantized_output` | i8 (540,960,16) scale 0.021448098123073578 | i8 (270,480,32) | `p03_weights.bin` i8 2048B = [cout=32][ky=2][kx=2][cin=16]，`p03_bias.bin` f16[32] | w_scale=0.0033439691178500652；分组输出 scale：c∈[0,16) q0=0.015869587659835815，c∈[16,32) q1=0.016404252499341965；`round(acc*(in_s*w_s)+bias) → /q_g → clamp s8` |
| 6 | encoder3.DownscaleStridedConv2x2 / `conv2d_k2s2b_quantized_output` | i8 (270,480,32) scale 0.017254404723644257 | i8 (135,240,64) | `p06_weights.bin` i8 8192B = [cout=64][ky=2][kx=2][cin=32]，`p06_bias.bin` f16[64] | w_scale=0.003348411526530981；q0=0.017495272681117058 (c<32)，q1=0.025647982954978943 (c≥32) |
| 9 | bottleneck.ResidualBlock_2 + UpscaleConvTranspose2x2 / `fasternet_block_ct2d_add` | main i8 (135,240,64)（FNB 输出 @ scale 0.02685534581542015）+ skip i8 (270,480,32) @ 0.017254404723644257 | i8 (270,480,32) | 前半 FNB：partial 3x3 groups=2(16ch each) + copy 后 32ch、1x1 64→128 ReLU、1x1 128→64 + residual；CT2D `p09_ct2d_weight.bin` i8 8192B = [ky=2][kx=2][cout=32][cin=64]，`p09_ct2d_bias.bin` f16[32] | CT2D w_scale=0.0028017559088766575，fnbOutputScale=0.02685534581542015，skip_scale=0.017254404723644257；out q0=0.02135251834988594 (c<16)，q1=0.028955304995179176 (c≥16)。`out[2y+py,2x+px,f]=round((Σ_c mid*W[f,c,py,px]*(fnbS*w_s)+bias[f]+skip*skip_s)/q_f) clamp s8` |
| 11 | decoder3.ResidualBlock_2 + UpscaleConvTranspose2x2 / `fasternet_block_ct2d_add` | main i8 (270,480,32)（FNB 输出 @ fnbOutputScale 0.026322178542613983）+ skip i8 (540,960,16) @ 0.021448098123073578 | i8 (540,960,16) | 前半 FNB：partial 3x3 groups=1（16→16，其余 16ch copy）、1x1 32→64 ReLU、1x1 64→32 + residual；CT2D `p11_ct2d_weight.bin` = [2][2][cout=16][cin=32]，`p11_ct2d_bias.bin` f16[16] | CT2D w_scale=0.0028482277411967516；out 单 scale 0.024364154785871506（全 16 通道）；公式同 p9（skip 加在量化前，fp32 域） |
| 13 | decoder2.ResidualBlock_2 + UpscaleConvTranspose2x2 / `convnext_block_ct2d` | main i8 (540,960,16) @ cnbOutputScale 0.12926477193832397 | **f16** (1080,1920,8) | 前半 CNB：3x3 16→16、1x1 16→32 ReLU、1x1 32→16 + residual；CT2D `p13_ct2d_weight.bin` = [2][2][cout=8][cin=16]，`p13_ct2d_bias.bin` f16[8] | CT2D w_scale=0.00706574646756053；无 skip；`out_fp16[2y+py,2x+px,f] = f16( (Σ_c mid*W[f,c,py,px])*(cnbS*w_s) + bias_f16[f] )`。注意 `tools/fsr4/fsr4_ref.py::run_cnb_ct2d` 的参考实现是：`a16=(acc*ct_scale).astype(f16)`，再 `(a16+bias16).astype(f16)`（两次 f16 舍入）；核对时以该参考为准 |

补充：
- 所有 stride2 下采样卷积 `K=2,S=2,P=0`，无边界 padding 需求（每个输出像素的
  2x2 感受野完整落在输入内）。
- 权重布局均已在 `tools/fsr4/model.json` 标注并验证：普通 1x1/3x3 conv 为
  `[cout][ky][kx][cin_storage]`（int8/f16 均如此）；CT2D 为
  `[ky][kx][cout][cin]`（注意轴顺序与普通 conv 不同，加载时需转成
  `[cout][ky][kx][cin]`，见 `fsr4_ref.load_ct2d_weight`）。
- pass 9/11 的 skip 来自编码器对应分辨率输出，是 pass 输入之一（`role="skip"`），
  scale 见上表；p13 无 skip。
- npz 参考 `tools/fsr4/tests/fsr4_ref_64x40_seed0.npz` keys：`input(40,64,7)f16`、
  `pass00(20,32,16)i8`、`pass03(10,16,32)`、`pass06(5,8,64)`、`pass09(10,16,32)`、
  `pass11(20,32,16)`、`pass12(20,32,16)`、`pass13(40,64,8)f16`、`output(40,64,8)f16`。
  320×240 的参考由 `tools/fsr4/fsr4_ref.py` 现算（测试环境有 torch 时）。

---

## 2. 相位拆解数学与精度验证

### 2.1 stride2 卷积（pass 0/3/6）

```
out[i,j,f] = Σ_{ky∈{0,1}} Σ_{kx∈{0,1}} Σ_c in[2i+ky, 2j+kx, c] · W[f,ky,kx,c]
           = Σ_{ky,kx} conv1x1( in[ky::2, kx::2, :], W[:,ky,kx,:] )[i,j,f]
```
定义相位张量 `P_{ky,kx}[i,j,c] = in[2i+ky, 2j+kx, c]`（形状 `[H/2, W/2, Cin]`）；
4 个 1x1 卷积分别用 `W[:,ky,kx,:]`（逻辑 `[Cout, Cin]`）。

- 整数路径（p3/p6）：每个 1x1 卷积 int32 乘加（|acc|≤127²·64≈1.0e6，4 相位
  之和 ≤4.2e6，int32 安全），**相位和后再统一量化**。离线：
  - p3：`sum(4 phase int32) == full stride2 int32` 0/5120；`4-phase quant == npz pass03` 0/5120。
  - p6：同上 0/2560。
- f16 路径（p0）：数学上 4 个 f32 相位部分和 + bias 后量化与参考等价；但若用 stock
  f16 conv，部分和会被舍入成 f16。离线精确性：
  - 4×1x1 f32 相位和再量化 == npz pass00：0/10240（差别只在 f32 累加顺序，
    pre-quant maxabs 4.77e-7，int8 tie 翻转 0/10240）。
  - f16 舍入仿真（64×40）：A 每相位 f16 后逐级 f16 加 = 139/10240 mismatch（maxerr 1）；
    B f16 相位转 f32 求和 = 80/10240；C f32 求和后舍入 f16 = 105/10240。
    320×240 的 A 方案：4395/307200（≈1.43%），maxerr 1。
  - 真机 f16 原型：device sum+host quant vs npz pass00 = **129/10240**，maxerr 1
    （离线 numpy f16 仿真 128/10240；device sum vs host interpret 334/20480）。

### 2.2 ConvTranspose2x2（pass 9/11/13）

对 stride=2,kernel=2,pad=0 的反卷积，每个输入像素 `(i,j)` 只贡献一个 2x2 输出块：
```
out[2i+py, 2j+px, f] = Σ_c in[i,j,c] · W[f, py, px, c]
                     = conv1x1( in, W[:, py, px, :] )[i,j,f]     (py,px ∈ {0,1})
```
即 4 个 1x1 卷积，各自输出一个输出相位；输出需要按 `(2i+py, 2j+px)` 交错。
离线验证（`tools/xmnpu_fsr402_stride2.py`）：
- p9：`interleaved 4 phases == conv2d_transpose_int32` 0/5120；epilogue 对 npz 0/5120。
- p11：同上 0/10240。
- p13：interleaved 0/20480；epilogue 对 npz bit-exact 0/20480。
- 4 相位 int32 与整张量 transpose 的等价性在 64×40 与 320×240 都验证过（0 差异）。

### 2.3 数值公式与舍入注意

- int8 量化：`round(x / out_scale)`，HLSL round 为 ties-to-even；clamp 到
  `[-128,127]`。乘 scale 的次序对 int8 不敏感（整数精确），但对 p0 的 f32/f16
  域要按参考：`acc*(in_scale*w_scale)`（f32 相乘后加 bias）再除以/乘以
  `1/out_scale`。
- p0 的 f16 输入、f16 权重：参考用 fp32 顺序累加 → `(acc+bias) / out_scale` →
  round → clamp s8；p0 prototype 中 host 量化与之逐位一致（除数用 float32
  `1/out_scale` 近似与参考可能差 0/10240，见 stride2 脚本输出）。
- p13 的 f16 输出：参考是 `a16=(acc*ct_scale).astype(f16)`、`out=(a16+bias16).astype(f16)`；
  自研/图编译器实现需复现这两次 f16 舍入，否则会有 1 LSB 级差异。

---

## 3. stock 能力结论（convSplitHW / TMA / gather / kc-asm）

| 能力 | 结论 | 证据 |
|---|---|---|
| convSplitHW stride>1 | **不支持**。20 参 xparam 无 stride/采样字段；`xnnlConvCreateGraph`（0x58ba2c）对 stride>1、dilation>1、group>1、非方核直接报错拒绝；convSplitHW 里 p14/p15 只影响输出形状/打包检查，不改变采样 | `notes/xmnpu-conv-feasibility.md` §2.1–2.4；`notes/xmnpu-conv-raw.md` |
| convSplitHW 支持形态 | stride=1、dilation=1、group=1、方核；常见 NHWC 形态 C%16==0、OC%16==0（f16 1x1 另有 OC∈{1,2,4,8} 的支持，完整约束见 `notes/xmnpu-conv-raw.md`）。本任务的 1x1 相位 conv（p0 C=16/OC=16、p3 C=16/OC=32、p6 C=32/OC=64、CT2D 堆叠后 p9 C=64/OC=128、p11 C=32/OC=64、p13 C=16/OC=32）均落在支持范围。20 参 ABI 可 raw-node 直调（`tools/xmnpu_conv_ops.py`），f16/i8 输出与 xnnl golden 逐字节一致 | `notes/xmnpu-conv-feasibility.md`、`notes/xmnpu-conv-raw.md`、`tools/xmnpu_conv_ops.py` |
| TMA 描述符 stride | **不可用**。64B 描述符（`tools/xmnpu_kgraph_run.cpp::build_tma`）只有 fmt/flags/gid、3 组 dims（P1/P2/P3），无 stride/base 采样字段；runner 也只能传 dims（`--arg tma:...`）。只支持连续 tile load/store，不能做 stride2 采样、im2col、跨步写回 | `tools/xmnpu_kgraph_run.cpp`、`notes/xmnpu-isa-tile-smem.md`、`notes/xmnpu-conv-feasibility.md` §3 |
| stock gather | **可用，且是唯一任意索引原语**。kernel `gatherInt8TmaSt/gatherFloatTmaSt/gatherHalfTmaSt`（`elf30_gatherFloat.elf`），11 参（out TMA 64B + data VA u64 + idx VA u64 + 若干 u32 如 outer/inner/K/D，完整 ABI 见 `notes/xmnpu-gather-raw.md`），输入任意 rank dims、axis、K 个 int32 索引、输出 `[outer, K, inner]`；越界索引填 0（可做 channel pad）；节点 `thdblk={32,K,1}`、dispatch `{1,1,outer}`、shared=0x20000。f16/i8/f32 已验证 | `notes/xmnpu-gather-raw.md`、`tools/xmnpu_graph_compiler.py` gather 节点、`tools/test_xmnpu_gather_graph.py`（12/12 真机 PASS） |
| gather 的 K 上限 | **K≤64 可用，K=128 失败**（本任务真机探针；K=16/32/64 通过，K=128 block={32,128,1} 时 rc=8、~2000ms 超时失败）。推测受线程块总线程数上限（≥2048）限制，65..127 未测。故单 gather 交错只覆盖 W2≤32 的 CT2D 形状（64×40 测试）；320×240/1080p 需要自研写回或分块方案 | `tools/xmnpu_fsr402_ct2d_interleave_probe.py` 真机结果（见 §4） |
| runner 输入文件约定 | plan 中所有 hex/idx/权重 buffer 必须 `--in-file name:file.bin`；漏传会被 0x55 pattern 填充（不是零），gather 拿到越界索引后 kernel 挂起/崩溃（Launch 返回 0 但 StreamSync/DeviceSync 非 0，rc=8/14，~2–5s） | 本任务踩坑记录；p0/ct2d 脚本已按此修正 |
| 稠密 cvt/quant | 设备侧 f16↔f32、i8 widening、scale/round/clamp 目前依赖 kc-asm 的 dense cvt/quant 内核（task-1；图编译器已有 quant/cvt 类 op，语义注意 lane 稀疏/稠密）；p0 原型暂在 host 做量化 | task-1 描述、`tools/xmnpu_graph_compiler.py` OPS、`notes/xmnpu-isa-quant.md` |

**结论**：stock 组合（gather + convSplitHW 1x1 + tile_add + dense cvt/quant）可以
*等价地*拼出所有 6 个 pass 的数学，但：
- 需要大批中间 buffer 和多次 kernel launch；
- p0 的 f16 中间舍入导致 1 LSB 级误差，不精确；
- CT2D 交错单 gather 只适用 W2≤32，全分辨率不可行；
- p9/p11 的“skip + 分组量化” epilogue 以及 p13 的 int8→f16 epilogue 仍缺设备
  端稠密逐元素内核。

---

## 4. 方案设计

### 4.1 方案 A：stride2（p0/p3/p6）

1. （可选/stock 路径）用 gather 做输入相位抽取（p0 原型已真机跑通）：
   - p0：通道 pad 7→16（dims `[H,W,7]`，axis=2，K=16，idx=`[0..6,0,0,...]`），得到
     `[H,W,16]`。行相位：dims `[H/2, 2, W*16]`，axis=1，K=1，idx=[0] 与 [1]，
     各得 `[H/2, 1, W*16]`（视作 `[H/2, W, 16]`）；列相位：dims
     `[H/2, W/2, 2, 16]`，axis=2，K=1，idx=[0] 与 [1]，各得 `[H/2, W/2, 16]`。
     共 1 pad + 2 row + 4 col = 7 个 gather，得到 4 个 `[H/2,W/2,16]` f16 相位。
   - p3/p6：i8 输入，无通道 pad 需求（C=16/32，conv 的 C=16/32 合法）；
     同样 2 个行拼接 + 4 个列 gather 取 4 相位 → `[H/2,W/2,C]`×4。
2. 4 个 1x1 conv（`convSplitHW`）：
   - p0：f16 1x1，C=16（逻辑 7，后 9 通道权重 0），OC=16；权重按
     `[oc][1][1][cin_storage=16]` 打包 4 份（`W[f,ky,kx,c]`，c<7 取原权重，
     c≥7 置 0）。输出 `[H/2,W/2,16]` f16 ×4。
   - p3/p6：i8 1x1，C=16/32，OC=32/64；4 次 `convSplitHW`（每个相位权重
     `[cout][1][1][cin]`，同 w_scale）的输出是各相位 **int8 量化值**，不能在
     stock 路径精确还原 int32 相位和（先量化再加会引入舍入误差）。想让 4 相位在
     同一 int32 累加器里求和，需要把相位拼到输入通道维（`4*C`）后做一次 1x1 conv，
     但 stock 没有 concat/写回拼接算子，且 p6 的 `4*C=128` 通道权重/输入拼接也
     超出 gather 的构造能力；**因此 int8 精确求和需要自研融合内核（或图编译器
     增加 int32 相位累加 op）**。
3. 求和/交错：
   - p0（stride2 下采样）4 相位结果形状相同，需要**求和**（无空间交错）：
     stock 路线 = 3 个 `tile_add_f16`（树形：`(c00+c01)+(c10+c11)`）；
     int8 精确路线 = int32/f32 域求和后统一量化，需要稠密 cvt/quant 或融合内核。
   - p3/p6 同样求和。

### 4.2 方案 B：CT2D 交错写回（p9/p11/p13）

**B1. 4×1x1 conv + 4 次 gather/写回**（朴素）：
- 4 个相位权重各做 1x1 conv；各输出 `[H/2,W/2,cout]`，然后需要把它们交错写入
  `[H,W,cout]`。输出交错 = 每个输出行由 2 个输入行相位交替组成，逐元素/逐行写回
  需要 scatter；stock 无 scatter，TMA 无 stride。

**B2. 单 conv(OC=4*cout) + 单 gather（本任务推荐/已验证的置换）**：
- 把 4 个相位权重沿输出通道维堆叠：`W'[g*cout + f, 1, 1, cin] = W[f, ky, kx, cin]`，
  其中 `g = ky*2 + kx`（顺序 `(0,0),(0,1),(1,0),(1,1)`），`cout` 为最终输出通道数，
  `cin` 为输入通道数。一次 1x1 conv 输出 buffer 形状 `[H2, W2, 4, cout]`，即
  每个像素的 4 个相位通道组：`[H2, W2, g, f]`（组内 f 连续）。
- 将该 buffer 视为 `[H2, 2*W2, 2*cout]`：
  - 切片索引 `i = x2*2 + ky`（`x2∈[0,W2)`，`ky∈{0,1}`），每片内容 `(kx, cout)`
    共 `2*cout` 个元素（`[]` 展平顺序：`(kx=0,f=0..cout-1), (kx=1,f=0..cout-1)`）；
  - 对 axis=1 做 gather：`K = 2*W2`，输出切片 `j = ky*W2 + x2`，索引
    `idx[j] = (j % W2)*2 + (j // W2)`；
  - 输出线性字节 = 每个 `y2` 内先 `ky=0` 整行 `W2` 片、再 `ky=1` 整行 → 恰好是
    `[2*H2, 2*W2, cout]` 的交错结果（kx 已在切片内容中连续交错）。
- 离线验证：p9/p11/p13 形状随机中间张量 → gather 输出 == numpy 交错参考
  `conv2d_transpose_int32` 的逐元素重排（3/3 exact）。
- 真机验证（`tools/xmnpu_fsr402_ct2d_interleave_probe.py --device`，gatherInt8TmaSt，
  与 numpy 交错参考逐字节比对）：
  - p9 的 64×40 尺寸：`--cout 32 --h2 5 --w2 8`（dims `[5,16,64]`，K=16）→
    **exact=True 0/5120**，~1.1 ms；
  - p11 的 64×40 尺寸：`--cout 16 --h2 10 --w2 16`（dims `[10,32,32]`，K=32）→
    **exact=True 0/10240**，~1.2 ms；
  - p13 的 64×40 尺寸：`--cout 8 --h2 20 --w2 32`（dims `[20,64,16]`，K=64）→
    **exact=True 0/20480**，~1.1 ms；
  - 额外宽度/通道压力点（`h2=20,w2=32`，K=64）：`cout=16` → 0/20480；
    `cout=32` → 0/81920（dims `[20,64,64]`，~1.3 ms）。
  - K=16/32/64 全部 PASS，K=128 FAIL。
- **限制**：K=2*W2 ≤ 64（真机 K=64 PASS、K=128 FAIL）→ 只适用于 W2≤32。
  CT2D 的输入是 FNB/CNB 中间张量 `mid[H2, W2, cin]`，输出是 `[2*H2, 2*W2, cout]`：
  - 64×40 测试（npz 参考）：p9 mid=(5,8,64)→out(10,16,32)，W2=8 → K=16；
    p11 mid=(10,16,32)→out(20,32,16)，W2=16 → K=32；p13 mid=(20,32,16)→
    out(40,64,8)，W2=32 → K=64。三者均在真机通过的 K=16/32/64 集合内。
    另有 h2=20,w2=32,K=64 的 cout=8/16/32 真机探针（见上）。
  - 1080p 全分辨率：p9 mid=(135,240,64)，W2=240 → K=480；p11 mid=(270,480,32)，
    W2=480 → K=960；p13 mid=(540,960,16)，W2=960 → K=1920。均超过 K=64，
    单 gather 不可行（需要 K>64 的分块方案或自研交错写回内核）。
- 权重布局：CT2D 原始权重是 `[ky][kx][cout][cin]`，堆叠后给 conv 的
  `[oc=g*cout+f][1][1][cin]`；int8 权重 scale 仍用 CT2D w_scale；conv 输出若走
  stock convSplitHW i8，会被其 SDP 量化成 int8（不能再做 fp32 域 skip/scale 合并），
  所以 B2 只适合“conv 输出中间态需要 f32/int32”的自研 conv 或 f16 conv（p13 输入
  int8 需先转 f16，精度/舍入会变，不推荐）。

**B3. 自研交错写回内核**：对 W2>32，自研内核在 TMA store 前把 4 相位按 2x2 交错
放进输出 tile（或做融合的 CT2D conv+epilogue），是生产路线的必需项。tiled 写回
可用 `P1={W2,2,1}, P2={W2*2,2,...}` 的 dims 只表达连续 tile，不提供 stride；需
kernel 内部按 lane 重排（tile ALU 无跨 lane shuffle）或采用“输出通道/像素进 lane”
的重排映射，详见 §5 与后续探针。

### 4.3 边界与精度要点

- p0/p3/p6 均 P=0,S=2，无边界 pad；4 相位在输出分辨率下各自完整。
- p9/p11：skip 加在**量化前**的 f32 域，且与 CT2D 输出相位对应同一输出坐标
  （skip 形状 == 输出形状）；分组量化按输出通道前半/后半选 q0/q1。
- p13：CNB 中间张量量化在 cnbOutputScale=0.12926477193832397，CT2D 输出为 f16
  且参考有两次 f16 舍入；自研实现必须复现。
- stock f16 四相位 p0 路线误差实测 ~1% 像素 1 LSB（64×40 129/10240；320×240
  仿真 4395/307200），视觉上可能可接受但无法逐字节对齐参考。

---

## 5. 自研内核最小可行子集（引用 `notes/xmnpu-conv-feasibility.md` §3）

已具备的工具/能力（详见 `notes/xmnpu-isa-*.md`、`notes/xmnpu-conv-feasibility.md`）：
- tile path：512 lanes，f32/f16/u8 三种元素宽度（TMA load→vreg→ALU→TMA store），
  DemoAdd 18/18 真机 PASS；`a00/00`/`a20/00` 搬运。
- ALU `600/602` 家族：f32 add/mul/min/max/sub（无 FMA）；u8/i16 整型 mul/add/sub；
  比较；`702/05` NOT；`602` 支持 vreg–vreg 和 vreg–sreg 标量；运行期标量只有
  slot6/7；sreg 常量可用。
- **缺口**：无 FMA（每条 MAC = 1×mul + 1×add = 2 条 ALU/512 MAC-lanes）；无跨 lane
  shuffle/reduce/gather/im2col；无 i8→f32/i32 widening、无 i32 乘加、无 f16→f32
  cvt（除非 kc-asm dense cvt 补齐）；VMEM load/store 只有固定宽度与固定 stride。

可行的映射（同 feasibility note）：
- **lane = (pixel p, oc)** 方案 A2（推荐）：选择 tile 内 P 个像素 × OCt 个输出通道
  填满 512 lanes（如 OC=16→P=32；OC=32→P=16；OC=64→P=8；OC=8→P=64）。权重在
  host 预排成 `[tap, ic, OCt]` 并跨 P 重复；输入需广播到 OC 维（TMA 零 stride
  广播 [待证] 或 host 预展开广播缓冲）。
- 每 tap（每个 (kh,kw,ic)）：1 次权重 load（跨空间复用可摊薄）+ 1 次输入广播
  load + 2 条 602（mul、add）完成 512 MAC-lanes。若 1 instr/cycle、1–1.5 GHz：
  256 MAC/cycle/核，理论 ~0.5–0.8 TMAC/s（不含 load/launch 开销；待真机测吞吐）。
- **stride2**：相位抽取可用 stock gather 产生 4 个连续相位张量，自研内核只需做
  “1x1 相位卷积 + 4 相位 f32/int32 累加 + 量化 epilogue”；或内核内按 phase 分别
  TMA load 连续相位缓冲（无需 stride2 描述符）。
- **CT2D**：内核内直接算 `conv1x1(in, W_phase)` 得到 4 相位，再在写回阶段交错；
  若拥挤，可用 B2 的单 gather 做交错（W2≤32 时），或自研交错写回内核做全分辨率。
- **int8**：设备无 i8 widen / i32 乘加；可行做法是 host 预展开 int8→f32（4× 内存/
  带宽），f32 对 `9×C×127²`（C≤64）精确（<2^24），或权重/输入转 f16（不精确，
  int8 和会超 f16 尾数）。p3/p6/p9/p11/p13 输入均为 int8，若全走 f32 自研内核，
  需评估带宽（1080p 张量 ~数 MB/pass）。更现实的是等 kc-asm 的 dense cvt/quant
  内核后做混合方案。

最小可行子集（MVS）建议：
1. 先补 kc-asm dense cvt/quant（f16→f32、f32→i8 scale/bias/round/clamp、i8→f32），
   让 stock 路线能跑完整 pass 并测端到端正确性/性能；p0 接受 ~1% 1-LSB 或改自研。
2. 自研只做一个融合内核家族：tile 512-lane、lane=(p,oc)、f32 累加（无 FMA 用
   mul+add）、bias、scale、round/clamp、可带 4 相位求和与 CT2D 交错写回。先按
   §6 探针验证“TMA 零 stride 广播/输入广播 load 成本/ALU 吞吐/交错写回”。
3. 在 MVS 验收前不投入完整 FSR4 全 pipeline 自研；stock + dense epilogue 是短期
   可交付路径。

---

## 6. 真机探针清单（后续）

已完成：
- [x] p0 全 stock 端到端原型（64×40）：mismatch 129/10240 maxerr 1（§4.1）。
- [x] CT2D B2 gather 交错置换（离线 3/3 + 真机 K=16/32/64 均 exact；K=128 失败）。
- [x] gather 缺少 idx `--in-file` 的失败模式（rc=8/14，0x55 填充）。

待做（按优先级）：
1. **gather K 上限精确阈值**：测 K=65..127，确认是 block 线程上限还是 K≤64 硬件
   字段限制；以及是否可以降低 thdblk（例如 `{32,K/2,1}` 循环两次）来支持更大 K。
   结果决定 CT2D 中间宽度 64..256 能否用 gather 分块完成。
2. **stock convSplitHW i8 的 SDP epilogue 能力**：解码 64B SDP 描述符是否含
   bias/per-channel out_scale/round/clamp（以及 residual skip 加）；若支持，p9/p11
   CT2D 的单个 int8 conv 可直接出量化结果，减少对自研 epilogue 的依赖（但 skip 加
   需确认是否能并入 SDP）。参考 `artifacts/xnnl/kernel_abi_all.json`、`tools/kernel_abi.py`
   与 `notes/xmnpu-conv-feasibility.md` §2.4。
3. **p3/p6 精确 int8 方案验证**：4 相位 gather（通道拼接 `4*C` 一次 conv 或 4 conv
   后 int32 求和）在 stock 上不可行（无 int32 输出），验证图编译器现有 dense
   quant 链路：f16/f32 中间 + epilogue vs 自研 int32 融合内核；同时确认 p6 的
   通道拼接 K=128 超 gather 上限的绕法。
4. **p0 融合自研/图编译可行性**：给 4 相位 f32 累加 + 量化 epilogue 做单内核原型的
   静态仿真；若用 stock conv 路线，量化 kernel（task-1）真机集成后测端到端。
5. **CT2D 全分辨率写回**：自研交错写回 tile 内核设计（lane 布局/输出 tile 宽度
   W2=120/960 的地址计算），或研究是否能用多 gather + 中间布局分块（需验证无
   concat op 情况下如何拼行）。
6. **TMA 零 stride 广播** 与 **VMEM/TMA 指令吞吐**：feasibility §3.4 的探针（自研
   内核 MVS 的前置）；同时确认 kernel 侧是否有跨 lane 数据重排可用（tile 指令
   以外的 d00/d20 家族？）。
7. **p13 f16 输出**：int8→f16 CT2D 的两次 f16 舍入实现（kc-asm dense cvt 或自研），
   与 npz pass13 逐 bit 对比。
8. **端到端时延/内存**：stock 多 kernel 路线 vs 自研融合路线的 launch 次数、
   中间 scratch 字节数与带宽估算。

---

## 7. 脚本用法与真机模板

- 离线验证全部 6 个 pass 相位拆解：
  `tools/mlvenv/bin/python tools/xmnpu_fsr402_stride2.py`
  （可选 `--ref PATH`、`--quick` 等见脚本 argparser；默认用 64×40 npz 参考）。
- p0 端到端原型：
  `tools/mlvenv/bin/python tools/xmnpu_fsr402_p0_probe.py --local-only`（仅离线 GC 仿真）
  `tools/mlvenv/bin/python tools/xmnpu_fsr402_p0_probe.py`（真机，自动锁设备）
- CT2D 交错 gather 探针：
  `tools/mlvenv/bin/python tools/xmnpu_fsr402_ct2d_interleave_probe.py`（离线）
  `tools/mlvenv/bin/python tools/xmnpu_fsr402_ct2d_interleave_probe.py --device --cout 8 --h2 20 --w2 32`
  （`--cout 32` 覆盖 p9 通道；`--h2/--w2` 指定输入空间尺寸，K=2*w2）
- 设备执行模板（脚本内部封装）：
  ```
  adb -s 192.168.233.158:5555 push <plan/elf/bins> /data/local/tmp/fsr4_npu/xmnpu/<sub>/
  adb -s 192.168.233.158:5555 shell 'su -c "{ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu/<sub> && \
    LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 timeout 30 \
    ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. --in-file <buf>:<file>.bin ... \
    --out-file o:out_o.bin; } 0< /data/local/tmp/fsr4_npu/.devlock"'
  ```
  当前 runner 在设备 `/data/local/tmp/fsr4_npu/xmnpu/`，本地产物在
  `tools/npu/out/xmnpu_kgraph_run`；gather ELF 设备上 `../elf30_gatherFloat.elf`；
  conv ELF 在 `artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`（已 push）。
- 产物目录：`artifacts/xmnpu/fsr402_p0proto/`（p0.plan、x.bin、4×c*__w.bin、
  gather idx、out_sum.bin）；`artifacts/xmnpu/fsr402_ct2d_probe/`（ct2d.plan、
  d.bin、o__idx.bin、out_o.bin）。

---

## 8. 开放问题

- CT2D B2 的单 conv(OC=4*cout) 需要 `cout*4` 输出通道的 1x1 conv；stock f16 conv
  的 OC 限制（OC%16==0 或 1/2/4/8）对 cout=16/32 给出 64/128 合法，但 p13 的
  int8→f16 不能直接由 stock i8 conv 完成。
- gather 的 `inner` 维度与输出切片布局已验证对 i8/f16 可行，但 p9/p11 的
  skip 加与分组量化属于 conv 后 epilogue，stock 路径需拆成多个 kernel 并做
  f32 中间；等 kc-asm dense cvt/quant 内核落地后重测端到端精度。
- 自研内核的“输入广播”依赖 TMA 零 stride 支持或 host 预展开（带宽代价），
  feasibility §3.4 探针未做；这是自研路线的最大不确定性。
- 权重内部重排格式（xnnl GetDataReorder 的块布局）未完全反解；当前 raw-node
  conv 走直接打包 / i8_reorder 已验证可用，对自研无影响。

---

## 9. task-3 真机更新（2026-12-18，详见 `notes/xmnpu-mvs-probe.md`）

- **SDP（s4）已解**：64B 头 `[xs,xb,ewS,ewB,actS,cs,cb]` + per-OC 数组按 32 通道 chunk
  （`offset=16+(g*n_arrays+a_idx)*32`）；公式 `d=acc*xs+xb; q=d*cs+cb; y=clamp(RNE(q),-128,127)`；
  p17/p18∈1..8 选标量/数组；`header[2..4]` 实测无效（无激活/残差）。f16 路径忽略 SDP，
  该 ELF 不支持混合 dtype → p0/p13 不能靠本 ELF SDP；p3/p6/p9/p11 的 i8 epilogue 可由 SDP 承载，
  但 p9/p11 skip-add 需另节点/写回后处理（SDP 无外部加法）。
- **gather K 上限=64**（K=65 起 FAIL，分块参数亦 FAIL）；全宽 CT2D 用 W2 分块（每块 32 像素、
  K=64）真机逐字节 PASS（1920 宽末块 exact，ndiff=0/8192）→ 单 gather 交错大 K 不可行，需分块+写回编排。
- **TMA 零 stride 广播：实测排除**（改形状只截断+补 0，无周期重复）；自研卷积只能靠重复 TMA load
  或 host 预展开。
- **MVS bench**：TMA 持续 ~10–11 GB/s；512-lane block 行 ~0.21–0.23 µs（受 block 发射/TMA 主导）；
  自研 stride2 p0 估算 5–30 ms/相位层（缺 FMA/广播），仍只适合融合/兜底；探针清单见
  `notes/xmnpu-mvs-probe.md` §5。

## 10. task-10 p3/p6 端到端更新（2026-12-18 04:05，详见 `notes/xmnpu-fsr402-p36-e2e.md`）

- p3/p6 图已实现并**本地 PASS**（`tools/xmnpu_fsr402_p36_e2e.py`、`tools/test_xmnpu_fsr402_p36.py`）：
  `dense_s8_f16 → 行/列 gather 四相位 → 4×convSplitHW f16 1x1 → tile_add_f16 树 → dense_f16_f32 →
  elem_affine_f32(in_scale,bias) → elem_mul_f32(per-channel 1/out_scale) → stock_quant_f32_i8(scale=1)`。
  本地（GC.interpret）vs `approx primary` 0 mismatch；vs exact：64×40 p3 89/5120、p6 31/2560；
  320×240 p3 2561/153600、p6 1095/76800（全 max 1 LSB），4 相位 conv 输出 bit-exact。
- p3/p6 采用本 note §4.1 方案 A 的 stock 路线；相位卷积权重先 `f16(w_i8*w_scale)` 反量化，epilogue
  由 elem 内核承担（比 §9 的 SDP 方案更直接支持无 bias/双 scale/向量乘）。
- 全 1080p 需行分块：p3/p6 输入 `(540,960,16)` / `(270,480,32)`，`row_chunks` 得 25 / 13 块
  （22 行/块，`p5+p6=506880 < 0x80000`、`L%512==0`、`OH*OW≤5280`）。
- **真机验证 blocked**：设备 03:50 重启后 `su` 丢失（root shell 不可用），待恢复后跑 `--verify` 并补结果。
