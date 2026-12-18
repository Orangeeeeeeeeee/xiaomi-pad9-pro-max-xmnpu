# xmnpu MVS 探针与 SDP / gather K / bench 结论（task-3 kc-mvs, 2026-12-18）

范围：在 `notes/xmnpu-stride2-ct2d-design.md`（task-2，FSR4 4.0.2 四相位拆解与 CT2D 方案）基础上，
闭合四条路线的关键盲区：**stock convSplitHW 的 SDP epilogue**、**gather K 上限与全分辨率分块**、
**TMA 零 stride 广播**、**MVS 自研 tile 内核的 ALU/TMA 实测吞吐**。
所有真机结论均在设备 192.168.233.158:5555（root，`flock /data/local/tmp/fsr4_npu/.devlock` 串行，
`LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64`，timeout）测得；
脚本：`tools/xmnpu_fsr402_sdp_probe.py`、`tools/xmnpu_fsr402_gather_kprobe.py`、
`tools/xmnpu_fsr402_mvs_probe.py`。未修改系统分区/他人文件/ONNX 前端/graph compiler。

## 0. TL;DR

1. **SDP 可配置、能力比预期强（i8→i8）**：s4/SDP 缓冲区 64B 头 + per-OC float 数组，按 **32 通道 chunk × 槽宽 32 float**
   布局；公式 `d=acc*xs+xb; q=d*cs+cb; y=clamp(RNE(q),-128,127)`（f32 累加；cb 在 RNE 之前相加）。
   `p17/p18 ∈ 1..8` 选择 scale/bias 各取标量(per-tensor)或数组(per-channel)，另有 1/2/3/4 的“仅 scale/仅 bias”；
   `header[2..4]`(ewScale/ewBias/actScale) 在 i8 p17=5/p18=5 探针中**完全无效**（无激活/外部 residual 能力）。
   **但该 convSplitHW ELF 是 dtype 专用模板**：f16 输入→f16 输出（p16=0,p19=1）时 **SDP 被完全忽略**（逐项验证）；
   i8→i8（p16=1,p19=0）时 SDP 生效；**混合 dtype（f16→i8、i8→f16）该 ELF 不支持**（f16→i8 挂起；
   i8 加 p19=1 仍输出 i8）。所以 p0（f16→i8）与 p13（i8→f16）**不能靠本 ELF 的 SDP 完成**；
   p3/p6/p9/p11 的 i8→i8 epilogue（bias、双 scale、per-channel、tile_add skip 的 post-quant 域）**原则上可由 SDP 承担**，
   但 skip residual（p9/p11 需要 `+skip*skip_scale` 在量化前/后按特定顺序）SDP 未暴露外部输入加法 → 仍需验证组合顺序。
2. **TMA 无零 stride 广播**：P1/P2/P3 只吃张量维度（W,R,1 等），无 stride 字段；改形状只会得到“前 W 个连续元素 + 越界补 0”，
   没有周期重复/广播。自研卷积无法靠 TMA 做“x 标量广播到 512 lanes”；只能 host 侧预展开或靠 gather/多 load。
3. **gather K 硬上限 64**：`thdblk={32,K,1}` 下 K=63/64 PASS，K=65 FAIL（K=66/96/128 也 FAIL）；
   把 K 拆 64+余数（by64/by32）仍 FAIL（该 gather ELF 单块内不自带 K 分块循环，索引/输出偏移没跨块）。
   **绕法**：对 K 维做 W2 分块，块内 K≤64（每块一个 gather），已真机验证 1920 宽 CT2D 末块内容逐字节正确（§2.3）。
   全分辨率 CT2D 需“多块 gather + 写回编排”，不能单 gather 完成。
4. **MVS 自研吞吐**：实测 TMA 持续约 10–11 GB/s（f32 3-buffer add 10.9 GB/s，f16 3-buffer add 10.0 GB/s），
   512-lane block 行成本 ~0.21–0.23 µs（与 dtype 近似无关，受 block 发射+TMA 主导）。
   自研 conv 缺 FMA、缺 im2col/gather、缺 TMA 广播，load 流量 ~每输出 576–640 B（no-reuse worst-case），
   1080p p0 级别输出需百毫秒量级（粗估；stock conv raw 走固定微码快一个量级以上）。
5. **p0 近似路线的误差**：4 相位 f16 conv 求和+host 量化，与 npz pass00 差 129/10240（1.26%，maxerr=1 LSB）；
   误差来自 f16 相位输出舍入。要精确（0 误差）只能用 f32 累加的自研 stride2 卷积（或发布方 FSR4 的融合实现）。
   是否可接受取决于端到端容差；当前“近似可用”。

---

## 1. convSplitHW SDP（s4 / epilogue）字段级结论

证据：`tools/xmnpu_fsr402_sdp_probe.py`（子命令 `modes fields layout f16 scalar index layout2 f16s`）；
host 临时输出 `/tmp/xmnpu_mvs_sdp/`；反汇编 `artifacts/xnnl/xnnl-conv-abi.md` + 本次静态核对。
设备目录 `/data/local/tmp/fsr4_npu/xmnpu/mvs`。

> **生产落地（2026-12-18，task-4）**：本节最终布局/模式已实现为 `tools/xmnpu_conv_ops.py::sdp_plan/make_sdp`，
> 接入 `xmnpu_graph_compiler.py` 与 ONNX `QLinearConv`（bias/OC>32/chunk），真机 19/19 PASS；
> 细节与验证表见 `notes/xmnpu-conv-raw.md` 文末「SDP 生产实现 + QLinearConv per-channel/bias（task-4）」。

### 1.1 缓冲区几何

（真机原始输出：`/tmp/xmnpu_mvs_sdp/sdp_index_oc{8,16,32,64}`、`sdp_layout2_oc{...}`、`sdp_fields`、`sdp_modes`。）

- s4 描述符在 conv 参数里是 TMA 描述符（与 s0..s3 同 64B），TMA box 指向一块 u32/float 数组；
  ELF 固定配置下 s4 的 N 维（元素数）受 **TMA tile 1KB(≤256 floats)上限**约束：脚本注释记录
  `N kept <= 256 floats (1024 B); 272-float s4 loads as zeros (TMA box limit)`。
  注意按实测布局 OC=64 且 4 个数组需要 `16+2chunks×4×32=272 floats` > 256 → **OC=64 四数组不可能在单个 s4 tile 内装下**
  （OC=64 两数组 16+2×2×32=144 可行；OC=32 四数组 16+1×4×32=144 可行）。s4 真实上限/对齐待锁死（P4）。
- 数据布局（最终核实，见 §1.2）：头 64B = 16 floats；之后每个“活跃数组”占 **32 floats = 128B 槽**，按 32 通道 chunk 排列：

```
offset_float(array a, chunk g) = 16 + (g * n_active_arrays + a_idx) * 32
chunk g 覆盖 oc ∈ [32g, 32g+32)，槽内前 min(32, OC-32g) 个 float 有效，其余忽略
活跃数组顺序：先取 p17 启用的 xs/xb（a_idx 依次 0,1），再取 p18 启用的 cs/cb
```

- 单数组模式（p17=7 的 xs，或 p17=6 的 xb；p18 同理）：按 **1 array × chunk** 排，OC=8/16/32/64 实测有效值都连续落在
  float 16..16+OC-1（如 OC=64 即 16..79 连续——注意这与下面“两数组”规则在数学上等价于每 chunk 一个槽）。
- 两数组模式（p17=8 的 xs+xb，或 p18=8 的 cs+cb）：实测
  - OC=8/16/32：xs@[16..16+OC-1]，xb@[48..48+OC-1]；
  - OC=64：xs@[16..47] 与 [80..111]（chunk0/chunk1），xb@[48..79] 与 [112..143]；
  - OC=64 且 4 数组（xs,xb,cs,cb）：xs@16+0*32，xb@16+1*32，cs@16+2*32，cb@16+3*32（chunk0），chunk1 全部 +128 floats。
- `layout2` 探针（xb/cb 数组逐索引探针）确认上述 chunk 公式（xb/cb base=48；OC64 的第二 chunk base=112/144）。
- 头字段：`header[0]=xScale(xs)`, `header[1]=xBias(xb)`, `header[2]=ewScale`, `header[3]=ewBias`, `header[4]=actScale`,
  `header[5]=cScale(cs)`, `header[6]=cBias(cb)`, `header[7..15]=0`。
  **`fields` 探针证实 header[2..4] 在 i8 SDP 路径不参与计算**：设 hdr=[0.5, 0, 3, 4, 6, 1, 0], p17=5, p18=5 时
  输出=RNE(0.5·acc)（与把 ew/act 置 0 相同），无 relu/scale/residual 作用；同探针 `base` hdr=[0.5,1,1,0,1,0.5,2] 输出
  [3,3,3,4,4,4,4,4,5,5,5,6,6,6,6,6] 精确符合 `y=RNE(((acc·0.5+1)·0.5+2))`，`cbsat`/`clhi`/`cllo` 验证 clamp
  [-128,127] 与 `cb` 作用。因此 SDP 不能做残差加法/激活；p9/p11 的 skip-add 需另节点或写回后处理。

### 1.2 公式与模式（i8 输入/输出，p16=1,p19=0）

- 数据路：`acc = Σ w*x`（i32/f32 域，conv 主体）；SDP：
  `d = acc * xs + xb`（xs/xb 由 p17 选标量或 per-OC 数组；标量来自 header[0]/header[1]）
  `q = d * cs + cb`（cs/cb 由 p18 选标量/数组）
  `y = clamp(RNE(q), -128, 127)`，RNE=round-to-nearest-even（ties-to-even）。
  **cb 在 RNE 之前相加**（用 fractional cb 在 per-chn 数组模式下证明：`RNE(d*1+cb)` 而非 `RNE(d)+cb`）。
  标量 cb 是否同路径未用 fractional 单独区分（按同一运算链推断 pre-RNE；风险低）。
- `p17`（dequant 模式，默认 i8 per-tensor=5，per-channel=7；f16=0）：
  | p17 | xs 来源 | xb 来源 |
  |---|---|---|
  | 1 | 标量 header[0] | — (0) |
  | 2 | per-OC 数组 | — (0) |
  | 3 | 1.0 | 标量 header[1] |
  | 4 | 1.0 | per-OC 数组 |
  | 5 | 标量 | 标量 |
  | 6 | 标量 | per-OC 数组 |
  | 7 | per-OC 数组 | 标量 |
  | 8 | per-OC 数组 | per-OC 数组 |
- `p18`（quant 模式，默认 i8=5）映射与 p17 对称：1=cs 标量；2=cs 数组；3=cb 标量(cs=1)；4=cb 数组(cs=1)；
  5=cs+cb 都标量；6=cs 标量+cb 数组；7=cs 数组+cb 标量；8=cs+cb 都数组。
- 量化证据算例：header xs=1.0, xb=0.5；cs=1.0；per-chn cb=0.3；acc=1 → d=1.5；q=1.8 → RNE=2（pre-RNE）。
  q4 的 fractional 例子同样吻合。
- 饱和：clamp [-128,127]（clhi xs=100 acc1→100 acc2→127；cllo xs=-10 验证下限）。
- 模式 p17=7/8 但 s4 只给 64B 时，kernel 会读数组区（UB/零），xs=0 → 所有通道输出只由 xb 决定 → 用于验证模式位时
  必须显式给够数组大小。

### 1.3 f16 / 混合 dtype 与 p19

- p16=0（f16 权重/输入），p19=1：输出为 f16，恒等测试 1..16 对；把 p17/p18 设为 1..8 并铺满 s4（64B/144 floats 等）
  输出仍是纯 f16 acc（SDP 被忽略，没有 bias/scale/quant 作用）。**f16 路径无 SDP**。
- p16=0，p19=0（试图 f16 输入→i8 输出）：所有配置真机挂起（StreamSync timeout ~3.8–5.5s）→ **该模板不支持混合**。
- p16=1（i8），p19=0：正常 i8+SDP。
- p16=1，p19=1（试图 i8→f16）：输出仍按 i8 写出（i2f_z p19=1 raw i8=[1..8]，按 f16 解读为 subnormal）；p17=7/8 等组合输出乱值（非法组合）。
  → **i8→f16 混合不支持**；p13 的 f16 输出来自另一 ELF/或 xnnl 不走该模板（待查 ROM 内其它 conv ELF；见 §5 探针）。

### 1.4 对 FSR4 pass 的含义

| pass | 形态 | 本 ELF 可否 |
|---|---|---|
| p0 | f16 in 7ch, 2x2 s2, out i8 | ❌ f16→i8 混合不支持；f16 无 SDP |
| p3/p6 | i8→i8, 2 group scales（q0/q1 per-channel 数组） | ✅ 理论上 conv + SDP（xs=in_scale*w_scale, xb=bias, cs=1/out_scale per-OC 数组, cb=0） |
| p9/p11 | i8→i8, bias + per-ch out scale + **+skip×skip_scale** | ⚠️ SDP 管 bias/out_scale（header[2..4] 已证无效，无 residual/act）；skip 加法不在 SDP 字段内 → 需要 tile_add/独立节点；且 p9 的 fnb/局部卷积输出先 scale 到 skip 域再加 skip，需两步（中间存回）。 |
| p13 | i8→f16 | ❌ 本 ELF 不支持 i8→f16 |

注意：p3/p6 的 bias 在公式里是 `acc*(in_scale*w_scale)+bias` 再除以 out_scale；对应 SDP：`xs=in_scale*w_scale`, `xb=bias`, `cs=1/out_scale_arr`, `cb=0`。bias 是否需要预除、SDP 的 i32 acc 位宽与饱和点需真机 conv+SDP 整层对拍（见 §5 探针清单）。

---

## 2. gather K 上限、分块与全分辨率 CT2D

### 2.1 K 阈值（`tools/xmnpu_fsr402_gather_kprobe.py`，真机结果 `/tmp` + 汇报记录）

- 配置：gatherFloat ELF（`artifacts/xmnpu/gather_raw/elf30_gatherFloat.elf`→设备 `../elf30_gatherFloat.elf`；
  脚本内含搬运），`thdblk={32,K,1}`, `shared=0x20000`, 越界补 0。
- 结果：K=63 PASS、**K=64 PASS**、**K=65 FAIL**（ndiff 1037/1040）、K=66 FAIL、K=96/K=128 FAIL。
  分块变体：K=65 by64 FAIL(16/1040)、K=66 by64 FAIL(32/1056)、K=128 by64 FAIL、K=128 by32 FAIL。
- 判读：硬件/ELF 的 thdblk Y 维（K）上限为 64（或 idx/loop 打包约束导致 65 起越界），而该 gather 内核本身
  **没有沿 K 的块循环**（分块需要多个 gather 指令/图节点）。K≤64 时安全，且输出 `[outer,K,inner]` 一块写完。

### 2.2 全分辨率 CT2D 的分块 gather（真机 PASS）

- 场景：CT2D 输出 `[2H2,2W2,cout]`（eq. H2×W2 每像素 4 相位×cout），输入 4 相位源。设计文档 §4 的“单 gather 交错”
  需要 K=4*W2（W2=960→K=3840），远超 64，**不可行**。
- 分块：沿 W2 每块 32 像素 → 每块输出宽度 64（2×32），K=2*32=64（ky 行 2 相位）？本次探针验证的是
  **单相位交错**内容：从输入张量 dims `[H2, W2, 4, cout]`（等价 `[H2, 4W2*cout]` 的内层 `4*W2*cout`）中 gather
  某列块（x2 块 c..c+31）的 `[H2, 64, cout]` 输出，`K=64`（每行 32 像素×2 kx 相位）。
  - 脚本：`tools/xmnpu_fsr402_mvs_probe.py gather_chunk`（H2=8, W2=960, cout=8 f16；取 c=29，x2=928..959）。
  - 结果：**ndiff=0/8192 exact=True**（device 输出 vs numpy 参考），avg=1.186 ms；host GC.interpret 同样 exact。
  - 说明：`gatherChunk` 块映射 `{outer=H2, K=2*32, inner}`（具体 dims/axis 见脚本常量），每块输出写入目标连续区；
    要拼成最终 `[2H2,2W2,cout]` 还需按行/相位写回（见 §2.3）。
- 备注：`outer` 只能是输入/输出都保留的前缀维（gather 只展开一个轴），所以“行交错”(2H2) 也要另做一层；
  gather 本身无法完成二维交错写回。

### 2.3 交错写回（interleave）可行路径

1. **gather 做不了 2D 交错**：gather 输出 `[outer, K, inner]`，outer 前缀维保持原样，K 只展开一个轴；
   把 4 相位 `[H2,W2,cout]` 变 `[2H2,2W2,cout]` 需要同时重排行和列，单一 gather 无法完成（只能分步：先沿列展开成
   `[H2,2W2,cout]`，再按行交错；后者是对 outer 行的置换，需多 gather 按行集分段写出——每次 gather 输出行数可不同，
   但写回目标地址需分块 offset，图节点/runner 支持按 cu 写不同输出？当前 kgraph 输出文件是整块 buffer；分块 gather 每块
   输出可做独立图/独立 buffer，由 host 拼装或多次 dispatch）。
2. **stock scatter_nd（ELF07 `copyKernel`）**：`artifacts/mac-analysis/kernels/elf07_copyKernel.elf`，module `scatter_nd.mida`，
   家族 `scatterndF16/F32/U8/S8/U16/S16/U32/S32`，k_abi=0x620(i16/u16/f16)/0x820(8/32)，k_arg=16B，k_text=768B；
   可把 4 相位 buffer 按目标 index 散射到交错位置（每条目写 1 元素或向量，取决于 ABI）。ABI 未抓、未真机验证——列为探针。
3. **自研 tile 内核**：a20 TMA tile store 也只能按描述符连续写；要交错写需标量 VMEM store（`0x820`，地址在 sreg）
   逐元素/小步写，吞吐受标量路径限制（§3 手算）；或自研“4 相位合并”内核：vreg 中 gather/组合（无 shuffle）不可行。
4. **最简单工程方案**：CT2D 直接用 **4 次 1x1 conv（OC=cout）+ 1 次 tile_add（求和？CT2D 是转置不是求和）** 不行；
   CT2D 输出 `[2y+py,2x+px,f]` 需要四处写。可改用**输出侧分块**：每个相位独立 conv 输出到 `[H2,W2,cout]` 连续 buffer，
   再由 CPU/host 或 scatter kernel 交错（host 侧 memcpy 在 1080p×32×4 = 33MB 量级，~10ms 级；或 ONNX 图里直接
   用后续算子按相位下标消费 buffer，见设计 note 关于“图消费者”方案）。
   FSR4 后续 pass 是否可直接按相位布局消费：p3/p6 是 stride2 conv（输入 `[H2,W2,16]` 等）需要连续 4 相位嵌套；
   若 pass 间只经 xnnl 图串联，则**xnnl 图上没有 gather 消费者**（stock gather 节点是否可进 xnnl 图待查），所以仍需
   把相位布局物化成连续 `[H,W,C]`。

---

## 3. MVS 自研内核：实测与能力结论

脚本：`tools/xmnpu_fsr402_mvs_probe.py`，结果 `artifacts/xmnpu/mvs_probe/bench.json`、`tma_shape.json`、
`chunk/`；设备 ELF 目录 `artifacts/xmnpu/tile/elfs/`（DemoAdd 系列，已复制到设备）。

### 3.1 TMA 形状探针（tma_shape）

- 固定输入 A=512 f32 pattern 0..511，B=0，DemoAdd add；改 A/B 描述符 P1/P2：
  - base_512×1：输出 0..511（uniq 512，exact）；
  - 形状 4×128（P1 W=4）：输出 `[0,1,2,3,0,0,...]`（uniq 4）→ 只读前 4 个，其余按 OOB 补 0；
  - 形状 1×512（W=1）：全 0（uniq 1，只有元素 0 被读？）；
  - 形状 128×4：前 8 输出 0..7（uniq 128）。
- 结论：**TMA 不会重复/广播**；形状错配只会截断+OOB 零填充（且访问可能与 box 对齐相关）。
  自研卷积不能靠 TMA 零 stride 做广播式 MAC；可选替代：
  (a) host/上游先物化广播副本（带宽 ×512/OC_t 级，不现实）；
  (b) 每 tap 重新 TMA load 输入向量（lane=像素）或把 OC 放内层、让输入在每条 512-lane 指令上重复出现（需 host 预展开）；
  (c) 在 kernel 内用标量/标量-向量混用（vreg-sreg 标量模式）广播单个 x：需逐元素加载 scalar 并构造向量——无广播指令，
      ALU 不支持 immediate 标量 broadcast 到 vreg 全 lane 的乘加（602 mode=0 是 vreg 与 sreg 单标量逐 lane 乘？需确认；
      若 602 支持 vreg×sreg，则权重/输入可作 sreg 标量循环，但每 (tap,ic) 需把新值装入 sreg，可能用 d00 标量 load）。
- 备注：notes 里早先可行性文档已列“零 stride TMA 广播”为最大未知；**现已实测排除**。后续自研 conv 唯一现实路是
  **(b) 输入向量按 tap 重复 TMA load + ALU 累加**（每 tap 每 ic 一次 512-lane load + mul + add）。

### 3.2 实测吞吐（bench v2，`bench.json`）

| dtype/op | rows | avg ms | 说明 |
|---|---|---|---|
| f32 copy | 1 / 256 / 1024 / 4096 | 0.940 / 1.293 / 1.660 / 2.159 | 3 buffer 中 copy 用 2 |
| f32 add | 1 / 256 / 1024 / 4096 | 0.875 / 1.139 / 1.659 / 2.307 | |
| f32 mul | 1 / 256 / 1024 / 4096 | 0.977 / 1.126 / 1.733 / 2.199 | |
| f16 copy | 1 / 1024 / 4096 / 16384 | 0.953 / 1.550 / 1.845 / 5.175 | |
| f16 add | 1 / 1024 / 4096 / 16384 | 0.895 / 1.416 / 2.224 / 5.033 | |

- 斜率（剔除 ~0.8–0.9ms 固定发射开销）：f32 add 1024→4096：Δ0.649ms/3072 行 = **0.211 µs/行(512 lanes)**；
  f16 add 4096→16384：Δ2.809ms/12288 行 = **0.229 µs/行(512 lanes)**。
- 持续带宽：f32 add 4096 行 = 3×8.39MB / 2.307ms ≈ **10.9 GB/s**；f16 add 16384 行 = 3×16.78MB / 5.033ms ≈ **10.0 GB/s**。
- 结论：demo 每行 1 条 ALU + 3 次 TMA，单行成本几乎与 dtype 无关 → **瓶颈是每次 block/行的 TMA 发射与同步延迟**
  （约 0.21 µs/行），ALU 单条指令成本被掩盖（无法从本 demo 分离）。自研内核应尽量 **多行循环/长直指令串** 摊薄
  block 发射，但 TMA 总流量（~10GB/s）会成为带宽墙。

### 3.3 自研卷积估算（与 `notes/xmnpu-conv-feasibility.md` 校准）

以 p0 级 f16 3x3 stride2 卷积（in 7ch→out 16ch，1080p 输出 960×540×16，55.3M MAC/输出像素? 实际每输出像素 Σ 7×4×16=448 MAC，
总 960×540×16×7×4 ≈ 232M MAC，分 4 相位 1x1 后每相位 58M MAC）为例：

- 无 FMA → 每 512 MAC-lane 需 2 ALU（mul+add）；无 TMA 广播 → 若 lane=像素(512 像素/块)，每个 (tap,ic) 需 1 次输入
  TMA load（512×f16=1KB，f16）或 2KB f32；权重为标量（若可放 sreg/常量则 0 额外 load，否则需 load）。
  p0 4 相位等价 1x1：每像素 7×4=28 tap；每 512 像素块 28 次输入 load（28KB f16）+ 28×(1 mul+1 add)=56 ALU。
  但输出通道 16 个：若权重放标量 slot 每 oc 轮换，则每 oc 重复 28 次输入 load → 16×28=448 loads/块（448KB）
  → 极慢；若把 4 个 oc 的乘加用不同权重向量一次做（vreg 可存权重向量，权重不随像素变），每个输入 load 可对多个
  权重向量做 mul+add（每 oc 2 ALU），输入 load 只 1 次/块/tap。于是 512 像素×16 oc 的相位层：
  - 输入 load：28×1KB=28KB（若 f16/f32 按需）；
  - 权重：每 tap×oc 1 个 512-lane 向量（若为标量权重则用 sreg 广播模式，1 条 602 即可，无需权重向量 load；
    若必须 vreg 权重向量，则 28×16×1KB=448KB/块，不可接受 → 必须确认 602 mode=0 的 vreg-sreg 标量运算语义）。
  - ALU：28×16×2=896 条 512-lane ALU/块；总块数 = 960×540/512 ≈ 1013 块 → ALU ≈ 0.91M 条。
    若 1 条/周期 @1.2GHz ≈ 0.76ms（但 1080p 全层 4 相位？每个输出像素 28 tap 已包含 4 相位？实际 p0 输出像素
    960×540，每像素 16 oc，每 oc 28 tap（7ch×4 相位）→ 是总 MAC=960*540*16*28=232M；折 512-lane 满利用率
    =232M/512=453K MAC-lane；×2 op=906K ALU ✓ 与上面一致。）
  - TMA：输入 load 1013 块×28KB≈28MB；输出 960×540×16×2B=16.6MB（f16）；共 ~45MB @10GB/s ≈ **4.5ms**。
  - 但平铺成 1013 个 block 每块 ~28 loads + 896 ALU：若 28 loads × ~0.1µs 延迟或 block 发射 0.2µs → ~ms 级；
    实际每块需 28×16 条 ALU + 28 load，如果 load 与 ALU 不能充分重叠，延迟 ~0.2µs×(load 发射) + ...
    粗估 **p0 相位层 5–30ms**（取决于 TMA/ALU 重叠与 vreg 能否放 16 个 oc 累加器；vreg 最大 32，16 累加器+输入+临时
    可行）。对比 stock conv 微码走专用固定功能（预期亚毫秒~数毫秒），自研仅适合作为**融合/兜底或实验**。
    注意上面 28KB/块 已假设 16 个 oc 共享输入 load；若 sreg 标量广播不可用需权重向量 load 或 oc 分块，流量增至数倍。
- 大卷积层（3x3 C=64 OC=64 64×64，早先估算 151M MAC）：理论 ALU 0.59M 条、TMA load 视复用 9×64×64×64×2B≈4.7MB 起
  （不考虑权重/输入复用会×OC 倍）→ 若无广播且权重必须 load，最坏流量 9×64×64×64×2B×? 需设计数据复用。
  结论同 `notes/xmnpu-conv-feasibility.md`：**缺 FMA、缺 im2col/广播使自研卷积性价比低**。
- int8：无 i8→f32 直接转换/无 i32 MAC 向量（现有 602 只有整型加乘/比较，会溢出）；需 host 预转 f32（4× 内存）
  或借 kc-asm 的稠密 cvt（进行中）做 i8→f32 并逐 tap 转；仍比 f16 路线复杂。**p0 f32 精确累加原型**本次未实现（时间）。

### 3.4 MVS 最小可行子集（建议给 firmware/后续内核）

1. `DemoAdd`-式骨架：a00 load 输入向量 → 602/600 ALU（用 sreg 标量权重 if mode=0 可行；需先做 **1 条 NOP 差分**
   确认 602 vreg×sreg 的语义与操作数位置）；x20 store 输出。
2. 长循环内核：单 block 内循环多行（d60/01 b5l=loop 边界、d02/13 计数），摊薄 block 发射；目标 per-row 成本 <0.1µs。
3. 权重/偏置/scale 放 kernel 常量或参数槽（≤20 u32 args/更多 slot? 当前 ABI slot6/7 运行期 + immediate）；或权重向量
   TMA load 按块复用。
4. 写回：先用连续输出 + host 重组验证正确性，再决定是否做 scatter kernel（stock scatter_nd 或标量 VMEM）。
5. 若 602 vreg×sreg 标量广播成立，则自研 1x1（相位）卷积的 ALU 指令数：每 (tap,ic,oc) 2 条 602 / 512 像素；
   3x3 IC=16 OC=16：每 512 像素块 9×16×16×2=4608 条；p0 四相位 1x1 IC=7×4=28 tap 的等价：28×16×2=896 条/块。

---

## 4. p0 近似路线的误差评估

- 现状（task-2 原型）：gather(7→16) + 4 相位 f16 1x1 conv + 3 次 tile_add_f16 + host 量化，
  真机 vs npz pass00：**mismatch=129/10240（1.26%），maxerr=1 LSB**；offline 同 128/10240。
- 来源：f16 相位输出舍入（4 个相位各自 RNE 到 f16 后相加）。离线比较三种求和顺序/精度（A: f16 逐加、B: f16 转 f32 求和、
  C: f32 和再转 f16）mismatch 80–139/10240，均 ~1%；**不是求和顺序问题，是 conv 输出本身被 f16 舍入**。
- 缓解：若下游对 1 LSB 不敏感，该近似可接受；若需逐字节，必须用 **stock 单次 stride2 conv（p0 配置：C=7? 但该 ELF 需 C%16==0 且
  不支持 stride2）不可行**；或自研 f32 累加 stride2 内核（成本见 §3.3）；或找 ROM 里专用 FSR4 4.0.2 卷积 ELF（可能有 stride2/bias
  fused 模板，未盘点完）。p3/p6（i8 stride2）同理由 stock 无 stride2，同样需要自研或别的 ELF。

---

## 5. 后续真机探针清单（优先级）

| # | 探针 | 目的 | 入口 |
|---|---|---|---|
| P1 | 602 mode=0 (vreg × sreg) 语义差分 | 确认标量广播乘/加是否成立（自研 conv 的关键） | `tools/xmnpu_asm.py` / DemoAdd 单 word 改 602 |
| P2 | convSplitHW i8 + SDP 整层对拍（小 shape C=16,OC=16,3x3,p=1） | 验证 p3/p6 的 `xs=in_scale*w_scale, xb=bias, cs=1/out_scale` 与 i32 饱和、cb 位置、RNE | `tools/xmnpu_fsr402_sdp_probe.py` 扩 conv 整层脚本 |
| P3 | SDP `ewScale/ewBias`、`actScale` 段探测（header2/3/4） | 是否支持 residual/epilogue 缩放（p9/p11 skip 域） | 同 P2 |
| P4 | s4 TMA N 上限/对齐（N=144..272 边界） | 确定 per-channel 数组容量（OC64×4 数组最大 16+4×64=272? 按 chunk 公式 OC64×4 arrays = 16+2chunks×4×32=272 floats） | 同 P2 |
| P5 | stock scatter_nd (`elf07_copyKernel.elf` / `scatterndHalf`/`scatterndU8`) ABI 与真机 | 验证“相位 buffer→交错输出”散射写回吞吐/可行性 | `notes/xmnpu-scatter-nd.md`/新探针 |
| P6 | gather K 分块拼接（多 gather 块 + 输出 offset 或多图） | W2>32 的行交错写回；或 host 拼装成本评估 | `tools/xmnpu_fsr402_mvs_probe.py` 扩 |
| P7 | gather `outer` 行集/多行 gather 可否一次多行（thdblk Y 固定 K，X=32） | 减少块数，现每块只 `H2` 行（dispatch=H2），成本 1.19ms/小块 | 同上 |
| P8 | 查 ROM 其它 conv ELF（f16→i8、i8→f16、带 stride2 模板） | p0/p13 是否存在专用微码模板（若存在可绕过 SDP 混合限制） | `artifacts/mac-analysis/kernels` 清单/`.mida` 解包 |
| P9 | 自研长循环 512-lane 内核（P1 通过后） | 测 ALU 真实 issue 率与 TMA 重叠 | `tools/xmnpu_fsr402_mvs_probe.py` 新子命令 |

---

## 6. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
# SDP 布局/模式/f16/scalar
tools/mlvenv/bin/python tools/xmnpu_fsr402_sdp_probe.py layout
tools/mlvenv/bin/python tools/xmnpu_fsr402_sdp_probe.py layout2
tools/mlvenv/bin/python tools/xmnpu_fsr402_sdp_probe.py f16s
tools/mlvenv/bin/python tools/xmnpu_fsr402_sdp_probe.py modes
# gather K 上限（K=64 PASS，K=65 FAIL）
tools/mlvenv/bin/python tools/xmnpu_fsr402_gather_kprobe.py
# TMA 形状/J MVS 吞吐/分块 gather
tools/mlvenv/bin/python tools/xmnpu_fsr402_mvs_probe.py tma_shape
tools/mlvenv/bin/python tools/xmnpu_fsr402_mvs_probe.py bench
tools/mlvenv/bin/python tools/xmnpu_fsr402_mvs_probe.py gather_chunk
```
（以上脚本内置 adb push/pull 与 flock/串行化；设备目录 `/data/local/tmp/fsr4_npu/xmnpu/mvs`、
`/data/local/tmp/fsr4_npu/xmnpu/fsr402_gather_kprobe`、`/data/local/tmp/fsr4_npu/tile`。）

## 7. 变更记录

- 2026-12-18：新建本文件（task-3）；汇总 SDP 布局/公式/模式、f16/mixed 结论、K=64 阈值与 chunk gather 真机 PASS、
  TMA 形状探针、bench v2、自研估算与探针清单。
- 2026-12-18 00:43：落地并真机验证 SDP 生产实现（task-4 kc-sdp-int）：`CO.sdp_plan`/`make_sdp`
  chunk 布局与 p17/p18 1..8 模式、256 floats 上限报错；图编译器 `_conv_ref` 与 ONNX `QLinearConv`
  per-channel OC>32 + int32 bias 折叠（`xb=bias`）；`test_xmnpu_onnx_qconv.py` 19/19 真机 PASS
  （OC 64/128/224、p17 5/6/7/8、group2+bias；详见 `notes/xmnpu-conv-raw.md` §task-4）。
