# FSR4 4.0.2 pass0（conv2d_k2s2b_fp16）stock-kernel 设备端到端图（kc-conv / task-7）

日期：2026-12-18（Round 7）。真机设备：192.168.233.158:5555（root，全程 flock `.devlock`，未改系统分区）。

## 1. 结论

- **PASS**：pass0 的完整计算图（channel pad → 相位 gather → 4×stock convSplitHW f16 1x1 → tile_add f16 树和 →
  bias + stock Quant f16/f32→i8）已在设备上由 `xmnpu_kgraph_run` 一次 launch 执行。
  两种 dequant/quant epilogue 路线都与离线近似定义一致，最终 int8 对 fp32 精确参考仅 1 LSB 级差异：
  - 64×40：y32 vs exact **129/10240 (1.260%, max=1)**，device y32 vs 离线 primary **7/10240 (0.068%)**；
    y16 vs exact **156/10240 (1.523%, max=1)**，device y16 vs 离线 f16epi **5/10240 (0.049%)**。
  - 320×240（6 个行块，114 节点）：y32 vs exact **4344/307200 (1.414%, max=1)**，
    device y32 vs primary **290/307200 (0.094%)**；y16 vs exact **4815/307200 (1.567%, max=1)**，
    device y16 vs f16epi **297/307200 (0.097%)**。全部误差 max=1 LSB，无 >1 LSB。
- **发现两条 stock 内核的静默形状限制**（不报错但输出损坏，是 320×240 首次失败的原因）：
  1. **stock gather** `dispatchDim z = outer` 在 `outer > 65535` 时被截断：320×240 全分辨率
     channel-pad gather 的 `outer=H*W=76800`，设备仅写前 65536 元素（末尾 11264 行未写）。
     修复：行分块使每块 `outer <= 60000`。
  2. **stock convSplitHW（f16 1x1 pad0 C=16 OC=16）** 在输入+输出大小估计
     `p5 + p6 >= 0x80000 (512 KiB)` 时输出确定性损坏（局部区域值完全无关，且不是部分和）。
     `p5 = Hp*C*align16(Wp)*Bpp`，`p6 = OH*align512(OW*OC*Bpp)`；单独 `p6>` 256KB 或
     单独 `p5>` 256KB 不触发（见 §3 证据表），阈值是二者之和。修复：行分块使每块 `p5+p6 < 0x80000`。
     **2026-12-21 修正**：super_resolution 5x5 真机诊断（`notes/xmnpu-sr-fault-diag.md`）证明通用
     f16 约束为 **`p5+p6+p7 < 0x80000`**（p7 = 打包权重 `OC_pad*K'*K'*C_pad*Bpp`；本实验 1x1 C16→OC16
     的 p7=512 B，属噪声级，故当时只观察到 p5+p6 边界；严格 `<` 仍成立）。图编译器/lowering/convgen
     现已统一按三者之和守卫。
     320×240 取 40 输入行/块：`p5=409600, p6=102400, sum=512000`，6 块，全部通过。
- 真机 `DeviceSync`：64×40（19 节点/1 块）**4.335 ms**；320×240（114 节点/6 块，共 24 个 conv）
  **71.010 ms**。这是未优化原型的单次图执行耗时，不代表最终性能。
- 局限：只验证 pass0；分块在 host 侧拼接（块内独立，p0 stride2 行无关所以数学精确）；
  bias/quant 均已是图内节点（host 不参与逐元素计算）。全 pass 还需要 p3/p6/p9/p11/p13 的
  quant/SDP/CT2D 组合与输出重排（见 §6）。

## 2. 图结构（每行块 19 节点）

工具：`tools/xmnpu_fsr402_p0_e2e.py`（`--local-only` / `--verify --shape {64x40,320x240,both}` / `--diag`）。
离线近似定义复用 `tools/xmnpu_fsr402_approx.py`（见 `notes/xmnpu-fsr402-approx.md`）。

输入 `x`：f16 `[H,W,7]`（H,W 偶数；本 probe 由 npz 的 pass0 输入转换，权重/偏置来自
`tools/fsr4/model.json` 与 `p00_weights.bin` / `p00_bias.bin`）。

每块 rows `[r0,r1)`（`Hc=r1-r0` 偶数，`H2c=Hc/2`，`W2=W/2`，`L=H2c*W2*16`，要求 `L%512==0`）：

1. **channel pad gather**：`x` dims `[Hc,W,7]`，axis=2，K=16，idx `[0,1,2,3,4,5,6,0,0,0,0,0,0,0,0,0]`
   → `xp` `[Hc,W,16]` f16（第 7..15 通道补零，K=16，i4 索引）。
2. **行相位 gather**（2 个）：输入 `xp` dims `[Hc/2,2,W*16]`，axis=1，K=1，idx `ky`（0/1）
   → `row{ky}` `[Hc/2, W, 16]`。（等价于 `xp[ky::2]`）
3. **列相位 gather**（4 个）：输入 `row{ky}` dims `[Hc/2,W2,2,16]`，axis=2，K=1，idx `kx`
   → `ph{ky}{kx}` `[Hc/2,W2,16]`。（相当于 `xp[ky::2,kx::2,:]`）
4. **4 个 stock convSplitHW f16 1x1 pad0**：输入 `ph{ky}{kx}` `[H2c,W2,16]`，C=16，OC=16，KH=KW=1；
   每相位权重逻辑 `[16,1,1,16]`：`wp[oc,0,0,c<7] = w[oc,ky,kx,c]`，`c>=7` 填 0。
   输出 `c{ky}{kx}` f16 `[H2c,W2,16]`。f16 权重物理布局 `[KH][KW][OC][C]/C16-block`
   由图编译器 `xmnpu_conv_ops.py` 生成（`C=16` 时即 `[1][1][16][16]`）。
5. **树和**（3 个 `tile_add_f16`，长度 L）：`s0=c00+c01`，`s1=c10+c11`，
   `sum=s0+s1 = ((c00+c01)+(c10+c11))`。`L%512==0` 满足 tile 内核块长限制。
6. **epilogue 双路线**（同一前缀输出）：
   - `f16epi`（纯 f16 相位路径，等价于 `approx_p0` 的 `f16epi`）：
     `tile_add_f16(sum, bias16)`（bias16 为按像素平铺的 f16 `[16]`，长度 L）
     → `stock_quant_f16_i8(len=L, scale=OUT_SCALE, zp=0, scale_dtype=f32)` → `y16` int8 `[H2c,W2,16]`。
   - `primary`（等价于 `approx_p0` 的 `primary`）：
     `dense_f16_f32(sum)`（稠密 cvt f16→f32）→ `tile_add_f32(sum32, bias32)`（bias32 平铺 f32）
     → `stock_quant_f32_i8(len=L, scale=OUT_SCALE, zp=0, scale_dtype=f32)` → `y32`。
   - `OUT_SCALE = 0.012475206516683102`（model.json pass0 layer0 out_scale）。
   两条 epilogue 均在图内执行；host 只做输入打包、块输出切片拼接和指标统计。

实际使用节点/内核：stock gather `elf30_gatherFloat.elf`（`gatherFloatTmaSt` 等 f16 路径）、
stock f16 conv `conv_16x16_c16_oc16_3x3_f16.elf`（`convSplitHW`；1x1 参数由 TMA+标量描述）、
`demo_add_f16_add.elf`/`demo_add_f32_add.elf`、`dense_cvt.elf`（`f16_to_f32`）、
`quant.elf`/stock Quant 节点（`stock_quant_f16_i8` / `stock_quant_f32_i8`，见 `notes/xmnpu-quantraw.md`）。
ELF 列表与设备目录见脚本 `ELFS`/`DEV_DIR`（`/data/local/tmp/fsr4_npu/xmnpu/fsr402_p0e2e`）。

## 3. stock 内核限制与证据

### 3.1 gather outer 截断

- 320×240 最初不分块（1 chunk H=240,W=320）：channel-pad gather `outer = H*W = 76800 > 65535`，
  设备输出缺少末尾 11264 行，y16 vs exact 12.8% 全错；`--diag` 逐层 dump 显示
  gather 之后的 `xp`/`row`/`ph` 已在缺行，后续 conv 只是放大。
- 64×40（outer=2560）与 320×240 分块后（每块 outer = 40*320 = 12800）gather 输出全部精确。
- 分块条件：每块 `Hc*W <= 60000`（≤65535 留余量）；对 p0 相位 gather，col gather 的
  `outer=H2c*W2` 仅需 `<=65535`。

### 3.2 convSplitHW f16 1x1 的 512 KiB 总和边界

用 `/tmp` 临时探针（固定随机 f16 输入/权重，与本地 f32 参考比较，单次 launch 多个独立 conv 节点）
逐形状扫描，得到如下证据（f16 1x1 pad0 `H×W C→OC`）：

| H×W | C→OC | p5 (in) | p6 (out) | p5+p6 | 结果 |
|---|---|---|---|---|---|
| 40×160 | 16→16 | 204800 | 204800 | 409600 | pass |
| 50×160 | 16→16 | 256000 | 256000 | 512000 | pass |
| 51×160 | 16→16 | 261120 | 261120 | 522240 | pass |
| 52×160 | 16→16 | 266240 | 266240 | 532480 | **fail**：80 px（rows 0..1, cols 96..159） |
| 60×128 | 16→16 | 245760 | 245760 | 491520 | pass |
| 64×128 | 16→16 | 262144 | 262144 | 524288 | **fail**：~255 元素（row0 16 px） |
| 60×136 | 16→16 | 276480 | 276480 | 552960 | **fail**：~640 px（rows 0..6, cols 32..135） |
| 60×160 | 16→16 | 307200 | 307200 | 614400 | **fail**：1104 px（rows 0..16, cols 96..159 + row17 cols 96..111） |
| 80×100 | 16→16 | 286720 | 286720 | 573440 | **fail**：~276 px（rows 0..13, cols 80..99） |
| 127×64 | 16→16 | 260096 | 260096 | 520192 | pass |
| 129×64 | 16→16 | 264192 | 264192 | 528384 | **fail**：16 px（row2） |
| 40×128 | 16→32 | 163840 | 327680 | 491520 | **pass**（p6=320KB 单独不触发） |
| 64×128 | 16→8 | 262144 | 131072 | 393216 | **pass**（p5=256KB 单独不触发） |

其中 `p5 = Hp*C*align16(Wp)*Bpp`，`p6 = OH*align512(OW*OC*Bpp)`（`Bpp=2`，pad0、1x1 时 `Hp=H,Wp=W,OH=H,OW=W`）。
`sum = 0x80000` 整（64×128 16→16）即 fail；`sum = 0x7F800`（51×160，522240）pass，
说明边界就是严格的 `p5+p6 < 0x80000`。损坏区域是确定性的，坏值和精确参考无线性相关（不是漏算部分和，
也不是未初始化 0x55 填充）；具体硬件/指令机制未从 kernel 反汇编中定位，建议后续在
`convSplitHW` 内找 18-bit/512KB 边界并报告 xnnl 形状切分规则。

> **2026-12-21 修正**：上表全部为 f16 1x1 pad0 C16→OC16，p7=16*1*1*16*2=512 B；通用约束现已确认是
> 严格的 **`p5+p6+p7 < 0x80000`**（H=13/K=5/OC=64/C=16 的 5x5 探针 554,496 FAIL、342,528/518,144 PASS；
> 详见 `notes/xmnpu-sr-fault-diag.md` 与 `notes/xmnpu-m1-report.md` §8.1）。上表“64×128 sum=0x80000 fail”
> 在加 p7 后仍 fail；`51×160 sum=0x7F800`+512=523,776<524,288 仍 pass，故本表边界与修正一致。

对其它 dtype/kernel（f16 3x3、i8 conv）尚未扫描此边界，当前图编译器/ONNX 前端也尚未加统一 guard；
大形状接入时应同样分块或先做形状探测。

### 3.3 行分块规则（脚本 `row_chunks`）

取偶高 `rows`，使每块同时满足：
- gather outer：`rows * W <= MAX_OUTER = 60000`
- conv：`p5+p6+p7 < MAX_CONV_SUM = 0x80000`（对 f16 1x1 pad0 Cpad=16 OC=16：
  `p5=rows*16*align16(W)*2`，`p6=(rows/2)*align512((W/2)*16*2)`，`p7=16*1*1*16*2=512`；
  p7 为 2026-12-21 修正）
- `L = (rows/2)*(W/2)*16` 可被 512 整除
- 尾块需仍满足以上条件（脚本保守校验）。

结果：
- 64×40：`H*W=2560`、`p5=81920, p6=20480, sum=102400` → 1 块 `(0,40)`，`L=10240`。
- 320×240：`rows=40` → 6 块 `(0,40)…(200,240)`，每块 `outer=12800`、
  `p5=409600, p6=102400, sum=512000`、`L=51200`；总计 114 节点、228 buffers、126 edges。
- 所有块放进**同一个 plan**，一次 `xmnpu_kgraph_run` 发射；host 按块拼接成
  `[H2,W2,16]`（y16/y32 int8）或 sum f16，再做指标比较。块间无数据依赖（p0 是逐像素
  stride2 2x2 卷积），分块拼接精确。

## 4. 真机验证结果

执行命令：

```bash
# 重新编译无需 (纯 Python/图编译器)；本地仿真：
tools/mlvenv/bin/python tools/xmnpu_fsr402_p0_e2e.py --local-only --shape both
# 真机 (自动 push runner+ELF+plan+输入，flock 锁内执行，拉回输出)：
tools/mlvenv/bin/python tools/xmnpu_fsr402_p0_e2e.py --verify --shape both
# 逐层 dump (可选)：
tools/mlvenv/bin/python tools/xmnpu_fsr402_p0_e2e.py --verify --shape 64x40 --diag
```

结果（`artifacts/xmnpu/fsr402_p0e2e/results.json`，设备日志 `device_64x40.log` / `device_320x240.log`，
计划 `plan_64x40.xkg` / `plan_320x240.xkg`；64×40 为 1 块 19 节点，320×240 为 6 块 114 节点）：

| 指标 | 64×40 本地 | 64×40 真机 | 320×240 本地 | 320×240 真机 |
|---|---|---|---|---|
| y32 vs exact (mismatch, max LSB) | 128/10240 (1.250%, 1) | **129/10240 (1.260%, 1)** | 4368/307200 (1.422%, 1) | **4344/307200 (1.414%, 1)** |
| y16 vs exact | 159/10240 (1.553%, 1) | **156/10240 (1.523%, 1)** | 4830/307200 (1.572%, 1) | **4815/307200 (1.567%, 1)** |
| y32 vs primary (离线 primary) | 0 | **7/10240 (0.068%)** | 0 | **290/307200 (0.094%)** |
| y16 vs f16epi (离线 f16epi) | 0 | **5/10240 (0.049%)** | 0 | **297/307200 (0.097%)** |
| y32 vs 本地图仿真 | 0 | 7 | 0 | 290 |
| y16 vs 本地图仿真 | 0 | 5 | 0 | 297 |
| y32 vs f16epi | — | 54/10240 (0.527%) | — | 2222/307200 (0.723%) |
| y16 vs primary | — | 52/10240 (0.508%) | — | 2225/307200 (0.724%) |
| sum f16 vs 本地树和 | 0 | 327/10240 (3.193%, maxabs 0.001953) | 0 | 8642/307200 (2.813%, maxabs 0.001953) |
| sum vs primary_ref(f32) | — | 328/10240 (3.203%, maxabs 0.001953) | — | 8638/307200 (2.812%) |
| DeviceSync | — | **4.335 ms**（19 节点） | — | **71.010 ms**（114 节点） |

说明：
- `local y32==primary 0`、`local y16==f16epi 0`：图仿真与 `approx_p0` 的两种定义逐元素一致。
- device 与 local 的 y32/y16 仅相差约 0.07–0.1% 的 1 LSB：来自 `tile_add_f16` 在设备上的 f16 加法
  舍入与 numpy f16 仿真的极少数 1 ULP 差异（`sum` 有 2.8–3.2% 1 ULP 差，maxabs=0.001953=1 f16 ULP），
  经 epilogue 量化后只剩少量边界翻转；无 >1 LSB。
- y32（primary）与 y16（f16epi）的差异约 0.5–0.7%，均在 ±1 LSB；相对 exact 的 1.26–1.57%
  int8 1 LSB 翻转符合 `notes/xmnpu-fsr402-approx.md` 的近似误差结论。
- 真机 `LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`，日志见 artifacts 设备日志 tail。

## 5. 可复现设备/产物

- 设备目录：`/data/local/tmp/fsr4_npu/xmnpu/fsr402_p0e2e/`（runner + 6 ELF + 输入/输出 bin），
  锁：`/data/local/tmp/fsr4_npu/.devlock`。脚本内 `adb shell su -c "{ flock -x 0; cd ... ; LD_LIBRARY_PATH=... timeout ... ../xmnpu_kgraph_run ...; } 0< .../.devlock"`。
- 本地/仓库产物：`artifacts/xmnpu/fsr402_p0e2e/{results.json,results_dbg.json,plan_64x40.xkg,plan_320x240.xkg,device_64x40.log,device_320x240.log}`；
  临时中间 `/tmp/xmnpu_fsr402_p0_e2e/{64x40,320x240}`（含输入/输出 bin，可重建）。
- 主要代码：`tools/xmnpu_fsr402_p0_e2e.py`（本任务）；依赖 `tools/xmnpu_graph_compiler.py`、
  `tools/xmnpu_conv_ops.py`、`tools/xmnpu_gather_ops.py`（已有，未改动）、`tools/xmnpu_quant_ops.py`、
  `tools/xmnpu_cvt_ops.py`、`tools/xmnpu_kernels_dense.py`（kc-asm 的 stock quant/dense cvt），
  `tools/xmnpu_fsr402_approx.py`（离线近似）。

## 6. 后续工作（未完成）

1. 全 pass 设备图：p3/p6 需要 SDP i8 epilogue（per-channel scale 分块）或 f16+quant 路线；
   p9/p11/p13 需要 FNB partial conv + CT2D（相位/交错写回，见 `notes/xmnpu-stride2-ct2d-design.md` 与
   `notes/xmnpu-mvs-probe.md`）；p13 f16 输出 epilogue 需 dense i8→f16 + bias。
2. stock conv 512 KiB 边界的通用化：扫描 f16 3x3/i8、单独确认 p5/p6 系数；在图编译器/ONNX 前端的
   形状校验与自动行分块中加入 guard（当前只有本 p0 脚本分块）。反汇编 convSplitHW 找确切原因。
3. gather outer 65535 限制的通用分块接入（gather 图节点/ONNX Gather/Slice 大张量）。
4. 性能：当前每块 19 节点 + 每块 4 个 conv + 10 gather，launch 114 节点；可合并相位权重为一个
   1x1 conv（OC=64?）与 tile_add 树，或自研融合内核；DeviceSync 71ms 仅作功能基线。
5. 仍保留 2 条 epilogue 路线：若最终采用 f16 相位路径（f16epi），1 LSB 误差可接受性由上层决策；
   `primary` 的 int8 输出比 f16epi 更接近 exact（1.26% vs 1.56% @64x40；1.41% vs 1.57% @320x240）。
