# xmnpu 多 block / TMA 多行 tile 与 ALU 减法/乘法编码（kc-tiler，2026-12-17）

任务：`kc-multiblock`（tree `tree-ac58dd6671a9e29b`）= 突破多 block / 大缓冲（≥8MB），
查 `midaKernelNodeParams` 的 `dispatchDim/gridDim/thdblkDim/baseThdblkId/traversal` 与 xnnl
`grid>1` 内核的 block 索引机制；顺带 u8 mul 异常、f16/u8 sub 与饱和性；交付本笔记 + 可复用生成器/测试。

## 0. TL;DR

1. **多 block 配方（真机 17/17 PASS，R=16..8192 → 32KB..16MB 逐字节正确）**：
   ```
   TMA 64B 描述符（A/B/C 三个）显式字段：
       P1 = {W, R, 1}      P2 = {W, R, 1, 1}      P3 = {W, 1, 1, 1}
   xmnpu_elf_run: --arg tma:A:fmt:0:P1:P2:P3 （B/C 同理，gid 1/2；fmt: f32=3,f16=2,u8=1）
                  --dispatch R  --block 512  --shared 0x20000  --traversal 0
   ```
   - **P3[1] 必须 = 1**（“每个 dispatch 单元搬运的 tile 行数/box 行数=1”）。旧 runner 简写
     `tma:A:fmt:0:512xR` 会把 **P3 也填成 {512,R,1,1}**，这就是上一轮“dispatch>1 每个 block 重复
     同一 tile / R≥4 乱”的全部原因；显式字段后 R 行全对。
   - `dispatchDim[0]` 必须 = R：每 block 处理一行（row r = 连续内存偏移 `r*W*elem` 的 512 元素 tile）。
     `dispatch > R` 时多出的 block 把越界行**零填充**写进 C（C 需按 dispatch 行分配，否则越界）；
     `dispatch < R` 时未处理行保持原值（0x55）。
   - `gridDim` 对 DemoAdd 无效：`.k_info` word1 = 0（`GridDimEn=0`），loader 只发 dispatchDim 不发
     gridDim 扩展字；`--grid` 改的是 `np.gridDim`，根本不进 IB。`interleave∈{4,8}`、`traversal=1`
     对结果也无影响。
2. **吞吐**：8MB（R=4096）稳态 **1.65 ms**（3 buffer 读 A+B 写 C → **15.3 GB/s**；mb4 早测 1.536 ms
   ≈16.4 GB/s）；单次 8MB 2.45 ms；16MB（R=8192）3.59 ms；2MB（R=1024）稳态 1.18 ms。
   小数据受 ~1ms launch 固定开销支配。对比标量 `copyKernel` 65KB 14.2–14.8 ms（4.4 MB/s）：
   2KB 级 launch 开销就已 ~14× 快，2MB 级 ~1200×（吞吐口径）。
3. **ALU 补齐**：
   - **f32/f16 减法**：`602/01`（f16 用 `600/01`）的 **low bit22**：`low=0x00402101` → `v1 = v1 − v2`
     （bit22 = negate srcB）。unaryNEG 正是这么做的（`low=0x0040k10a`, srcA=v10=−0, srcB=v_k）。
   - **u8 减法**：`602/1a`（`low=0x2101`）→ `A−B mod 256`；u8 `602/01` + bit22 → `|A−B|`。
   - **u8 乘法**：`602/0e`（`0x0e..0x11` 同，`low=0x2101`）→ `A*B mod 256`。u8 的 `b4=0x00` 不是乘法
     （输出 0）；f32 的 `0x0e` 是 int32 乘。
   - **无饱和**：u8 add（`01` 与 int add `0x14..0x19` 相同）与 mul（`0x0e..0x11`）全部模 256 回绕
     （240+48→32，200+100→44，100×100→16）；u8 sub `1a` 也回绕（3−10→249）。扫描的 b4 0x00..0x1f
     中没有饱和变体。
4. 自测全过：单 tile 18/18（f32/f16/u8 × add/sub/mul/min/max/copy），多 block 17/17。

## 1. TMA 64B 描述符（raw 布局与实测字段语义）

来源：`notes/xnnl-kn-add.md` §2（与 xnnl dump 一致）+ 本任务真机字段扫描。runner `--arg tma:...`
生成同布局（`--arg raw:` 亦可）。字节偏移：

| 偏移 | 字段 | 说明 |
|---|---|---|
| 0x00 | u32 word0 | `(fmt & 7) | (3<<3) | ((gid & 0xffff)<<5) | (1<<26) | bit22`；fmt: 3=f32(4B)/2=f16(2B)/1=u8(1B)；gid=0/1/2；**bit22 必须 0**（xnnl DequantAdd 置 1 会静默不写） |
| 0x08 | u16 p1[0..2] | in/res 形状 {W,R,1}；标量 scale/bias 用 {AW,1,1} |
| 0x0e | u16 p2[0..2] | {W,R,1} |
| 0x14 | u8 p2[3] | 1 |
| 0x15 | 24+16-bit VA | 缓冲区设备 VA（40-bit @0x15..0x19） |
| 0x1a | u16 p3[0..2] | {W, box_rows, 1} |
| 0x20 | u8 p3[3] ×2 | 1（写两次） |
| 0x22 | u16 p3[0..2] | 重复 |
| 0x28..0x3f | — | 0（padding/未用） |

**实测字段语义（DemoAddKernel，f32，A/B 读、C 写）**：

| 字段 | 要求 | 反例证据 |
|---|---|---|
| p1[0], p2[0] | = W (=512) | p1[0]=256：仅 row0 正确（其余行 0）；p2[0]=256：各行前半对、后半错 |
| p1[1], p2[1] | = R（描述符行数） | 置 1（≠R）：row1 起损坏 |
| p3[0] | = W (=512) | 256 → 每行只有前 256 元素正确（半行）；1024 → 部分行整行垃圾 |
| **p3[1]** | **= 1（每 dispatch 单元搬 1 行）** | =R（R≥4）→ row0..3 损坏；=2/4 → 多行错误；2 行 tile 的 kernel 也失败 |
| p3[2], p3[3], p2[3] | = 1 | 改 2 失败（早期 kc-mix 笔记同结论） |
| VA | 缓冲区真实 VA（runner 从 `--buf` 自动填） | 手写 raw 时需与 `--buf` 分配顺序对应（dry 日志 `alloc A ... va=0x1000`，16KB 时 A=0x1000,B=0x5000,C=0x9000） |

注意区分：`W×R` 在描述符里是 **张量形状**（p1/p2），tile box 是 p3 = `{W,1,1,1}`。
xnnl 侧 tensor-inst 的 boxDim `{1,1,R,512}` 对应同一个“整张量形状”语义；xnnl `tools/npu/src/xnnl_kn_add_probe.cpp:356`
打印 `KN_DISP0` 默认 = R —— 即 **xnnl DemoAdd 本来就把 `dispatchDim[0]` 设为 R**（`xnnlGetDemoAddKernelInfo`
返回的 gridDim={R,1,1} 只是信息结构；内核 ELF `.k_info` GridDimEn=0，gridDim 不进 IB）。

## 2. launch 参数与 IB（loader）字段

- `.k_info` word1（offset +4）：`GridDimEn` bits0..2、`dispatchDim` bits3..5、`baseThdblkId` bits6..8、
  `PrintBuf` bit9。DemoAdd 为 0（stock 统计：GridDimEn 0×542/1×19/2×108/7×14/3×3；bit9 无）。
  `GridDimEn` 置位时 loader 才在 IB 发 gridDim 扩展字（w16..）。
- `xnode`/`midaKernelNodeParams` 字段（`tools/npu/src/xmnpu_elf_run.cpp`）：`--dispatch`→dispatchDim[3]、
  `--block`→thdblkDim[3]、`--grid`→gridDim[3]、`--shared`→sharedMemBytes、`--interleave`、`--traversal`；
  `baseThdblkId`/`subGridId`/`gridId` runner 固定 0（无开关）。
- loader（stock `xmnpu_elf` 加载路径，`notes/xmnpu-elf-format.md` 之外由本次静态补记）IB 头 16 字：
  ```
  w0 = 0x2 | ((gridId | interleave<<3) << 48)
  w1 = 0x102 | subGridId<<32
  w2 = 0x202
  w3 = 0x302 | resource<<32              resource: sreg(低8b) | vreg<<8 | dsmem字段<<24（DemoAdd 0x01000320: sreg=32,vreg=3,dsmem=128KB→1）
  w4..6  = 0x402/0x502/0x602 | baseThdblkId[0..2]<<32
  w7..9  = 0x702/0x802/0x902 | dispatchDim[0..2]<<32
  w10    = 0xa02 | (thdblkDim[0] | thdblkDim[1]<<12 | thdblkDim[2]<<24)<<32
  w11    = 0xb02 | entryVA低32<<32
  w12    = 0xc02 | ((entryVA>>32 & 0xff) | blocks<<8)<<32
  w13    = 0xd02 | control<<32
  w14    = 0xe02 | mode<<32
  w15    = 0xf02 | (stackVA>>9)<<32
  ```
  inline 参数从 w16 起；`dtype=3,type=1` 结构体参数复制到结构区、参数槽写入 8B 设备指针。
  （DemoAdd `.k_abi` = `20030001 30260000 18000000` → sreg=32,vreg=3,dsmem=128KB,control=0x2630,mode=0x18。）
- `--grid`: 由于 DemoAdd GridDimEn=0，实测 g∈{1,2,4,8} 与 g=1 完全一致（grid 参数未上线）。
- `--interleave`: 1/4/8 结果一致；`--traversal`: 0/1 一致；`--block`: 512（tile=512 元素；block>512
  不增大搬运量；block 应保持 512）。
- `--shared 0x20000` 固定即可（demoAdd `dsmem=128KB`，`.k_info` 无 smem 字段；R 增大不需要改 shared）。

## 3. 真机实验矩阵（DemoAddKernel 模板；ledger 数据在 `artifacts/xmnpu/multiblock/results/multiblock_test.json`）

| 配置 | 结果 | 证据 |
|---|---|---|
| R=1, disp=1, P1/P2={512,1,1}, P3={512,1,1,1} | 全对 | 基线 |
| R=2..8192, disp=R, P3[1]=1 | 全对（逐字节） | 本任务 17/17；R=4096 disp=4096 8MB 逐字节 |
| R=16/64/256/1024/4096/8192，disp=R | 全对 | mb4 + 本轮 |
| g=2/4/8（disp=R） | 与 g=1 完全相同 | mb1 |
| interleave=4/8, traversal=1 | 与默认完全相同 | mb3b |
| disp > R（R=4 disp=8 / R=8 disp=16） | 前 R 行对，越界行被 TMA 写 0 | NEG_disp_gt（diff=0 但 got 长度 2×） |
| P3={W,R,1,1}（旧简写 WxR 或 p3r） | 乱（R≥4 几乎全坏；2 行也失败） | NEG_old_WxR_syntax_r4 (diff 4079/8192)、NEG_boxrows2 (diff 2038/8192) |
| P1[1] 或 P2[1] ≠ R | row1 起损坏 | mb3 |
| P3[0]=256 / 1024 | 半行正确 / 部分行垃圾 | mb3b |
| P1[0]=256 / P2[0]=256 | 仅 row0 对 / 各行部分对 | mb3b |
| desc fmt=0（未用 3/2/1） | StreamSync=0 但 C 不写（保持 0x55） | 早期探测（`tma_fmt` 正确值 3/2/1） |

**时间/吞吐**（iters=20，取第 4..20 次平均；同设备负载有 ±10% 波动）：

| R | 数据（单 buffer） | 稳态 ms | 3-buffer 带宽 |
|---|---|---|---|
| 16 | 32KB | 1.05（单次） | — |
| 64 | 128KB | 1.06（单次） | — |
| 256 | 512KB | 1.15（单次） | — |
| 1024 | 2MB | 1.18（早测 1.08） | 5.3 GB/s |
| 4096 | 8MB | **1.65**（早测 1.536） | **15.3 GB/s**（早测 16.4） |
| 8192 | 16MB | 3.59（单次） | — |

基线对比：`copyKernel`（标量）65KB 14.2–14.8ms → 4.4 MB/s；`fillKernelAB` 65KB ~7.2ms → 9.0 MB/s；
`unaryABSFloat`（stock 8-tile 循环）16KB 0.97ms → 16.9 MB/s。本配方 8MB 1.65ms 时约 5.1 GB/s
（单缓冲写口径）；launch 固定开销 ~1ms，所以 <1MB 时提升主要来自省掉多次 launch/单条向量指令。

## 4. ALU 语义更新（u8/f16/f32；真机扫描 b4=0x00..0x1f，family 602/600，low=0x2101）

| b4（f32, family 602） | 结果（A=10,B=3） | u8（family 602）同 b4 | f16（family 600）同 b4 |
|---|---|---|---|
| 00 | mul：30 | 0 | mul：30 |
| 01 | add：13 | add：13（mod 256） | add：13 |
| 02 | min：3 | min：3 | min：3 |
| 03 | max：10 | max：10 | max：10 |
| 04..09 | =A（10） | =A | =A |
| 0a | 0 | 0 | 0 |
| 0b..0d | =A | =A | =A |
| **0e..11** | int32 mul（10×3=30） | **u8 mul：30 mod 256** | int16 mul（raw bits → 0） |
| 12,13 | 0 | 0 | 0.0008 |
| **14..19** | int32 add（13） | int8 add（13，mod 256） | int16 add（raw bits） |
| **1a** | int32 sub（10−3=7） | **u8 sub（A−B mod 256；3−10→249）** | int16 sub（raw bits） |
| 1b | 10/0 等 | 10 | 10 |
| 1c,1d | 3 | 3 | 3 |
| 1e,1f | 10 | 10 | 10 |

**low bit22（0x00400000）**：把“选中的第二操作数取负”（对 `602=0x600` 的 add 类 b4 有效）：
- f32/f16 `b4=01 low=0x00402101` → **A−B**（10−3=7；3−10=−7；5−7=−2；0−10=−10）✅
- u8 `b4=01 low=0x00402101` → **|A−B|**（3−10=7、10−3=7、5−7=2、10−0=10；无符号绝对值）✅
- f32 `b4=00` bit22 → −(A×B)；`b4=02` → −min(A,B)；`b4=03` → +max(A,B)（未变）；u8 `b4=0e` bit22 → +mul（未变）。
- int 类 `b4=14..1a` bit22 忽略（A+B / A−B 不变）。
- 其它 low 组合：`low=0x00401001`（srcB=1）→ 0；`low=0x00401201` / `0x00401002` → −A；
  `0x00402001`（srcA=1,srcB=2 之外）→ −B；`low=0x0040110a` / `0x0040210a` → 无效（0x0a 非合法 vreg，rc=8 垃圾）。
- 基于此 **subtract 的官方形态** = unaryNEG 模板（`unaryABSFloat` 内核 w61 `702/02 r10 low=0x80000000` 常负零 +
  循环内 `602/01 reg=k low=0x0040(k)10a`，srcA=10(−0), srcB=k, bit22 → `v_k = 0 − v_k`）。

**饱和性**：u8 的 add（`01`=int8 add `14..19`）、sub（`1a`）、mul（`0e..11`）全部**回绕 mod 256**，
未发现饱和变体（f32 `0x0e..0x11`/`0x14..0x1a` 是 int32 运算；f16 `0x0e..0x11`/`0x14..0x1a` 对 raw 16-bit 做整数运算）。

## 5. 复现与产物

- 生成器 `tools/xmnpu_kernels_tile.py`（已更新）：
  - `OPS = add, sub, mul, min, max, copy`（三 dtype 全 6 项）；`ALU_OPS` 表内嵌上述 b4/low；`SUB_BIT22=0x400000`。
  - `demo_add_args(dtype, rows=R, dispatch=None, block=512, ...)`：rows>1 自动生成显式
    `--arg tma:A:fmt:0:W,R,1:W,R,1,1:W,1,1,1`、`dispatch=R`、`buf_bytes=R*512*elem`；`box_rows != 1` 直接 raise。
  - `build_all()` 生成 18 个 ELF（`artifacts/xmnpu/tile/elfs/`，含新增 `*_sub.elf` 与 `u8_mul.elf`）。
- 单 tile 真机自测 `tools/xmnpu_kernels_tile_test.py` → **18/18 PASS**（`artifacts/xmnpu/tile/results/selftest.json`）。
- 多 block 真机自测 `tools/xmnpu_multiblock_test.py`（新）→ **17/17 PASS**（含 3 个反例）：
  ```
  python3 tools/xmnpu_multiblock_test.py --serial 192.168.233.158:5555 --bench --big
  ```
  结果 `artifacts/xmnpu/multiblock/results/multiblock_test.json`（R 扫描、逐字节对拍、ms、3-buffer 带宽）。
- 探针脚本存档：`/tmp/kc-tiler/mb/`（`ops2.py` 扫描 ALU、`negbit.py` bit22、`tma.py` raw 描述符、
  `mb3.py`、`mb4` 行/字段扫、`tmaexplicit.py` 显式字段验证）。本次正式入口为上面两个 tools 脚本。

## 6. 设备状态

本任务未写任何频率/调频节点（只读 sysfs）。收尾读数：
- `npu_freq`: cur=440000000, max=1530000000, governor=npu_freq_qos
- `gpufreq_top`: cur=238740000, max=1593600000, governor=userspace
- `gpufreq_core`: cur=576000000, max=1392000000, governor=dynamic
- `ddr_devfreq`: cur=1672000000, max=9600000000, governor=powersave
- CPU policies: policy0 xres 417792–2899200（cur 1497600）、policy4 xres 556800–2668800（cur 556800）、
  policy8 xres 1113600–4358400（cur 1113600）
（与 lead 记录的 440MHz / 238740000 一致；无漂移。）

## 7. 未决与下一步

1. **tile 尺寸是否可 >512 元素/行**：当前 W 固定 512（`a00/a20` 的 `low16` 槽 + `702/02` 的 `0x400` 步进常量）。
   可试改 `702/02 r2` 常量（`0x2000`→`0x4000` 等）与 `a00/a20` low 的 tile 槽，以及描述符 p3[0]=W 倍增至
   1024/2048 是否可行（本轮只验证 p3[0]=1024 与 W=512 不匹配时坏）。若可行，单 block 带宽可再乘。
2. **gridDim 扩展字**（`.k_info` GridDimEn bit0..2）与 `gridId/subGridId/baseThdblkId` 非 0 的行为未测
   （loader 发 gridDim 的契约见 §2 w16..；需改 `.k_info` word1 与 runner 无开关 → 可直接改 ELF 的 .k_info 验证）。
3. `xnnl` 如何把 `gridDim={R,1,1}` 写进节点（xnnlDemoAddCreateKernel 内部）与 mida 侧实际行为的关系可进一步
   反汇编确认；当前证据表明硬件只认 dispatchDim[0]。
4. 建议给 `tools/npu/src/xmnpu_elf_run.cpp` 的 `tma:BUF:FMT:GID:WxR` 简写修正：`P3` 应填 `{W,1,1,1}` 而不是
   `{W,R,1,1}`（或至少打印警告），避免后人复踩旧坑；属 kc-loader/kc-device 文件，未改动。
5. `c00/50`（sreg 读参数）与 `c00/20`（vreg/描述符上下文）各自角色、以及多输入（>2 A/B）kernel 的 tile
   描述符槽映射；stock unary 8-tile 循环模板能否改造成一次 dispatch 处理更大连续内存。
6. 吞吐天花板：3-buffer 15.3GB/s @8MB 是 DDR 读写混合口径；可用 `--iters`/多节点图（graph 批量提交）摊薄
   ~1ms launch 开销，需 xnnpu_kgraph_run 工具支持或 mida 多节点图实验。
7. 尚未验证 f16/u8 的 NaN/Inf/denormal，以及 `600/602` 之外 family（如 0x760 浮点？）是否还有别的算术指令。

## 8. 对旧笔记的勘误（已追加到 `notes/xmnpu-isa-tile-smem.md` 末尾）

- `notes/xmnpu-isa-tile-smem.md` §0 第 4 点 / §4 表 / §7 第 1 条中“单 dispatch 上限固定、`--dispatch>1`
  各 block 重复同一 tile、要更大数据只能靠 stock unary 多 tile 循环、多 block 需 block 索引指令”的说法
  **已被推翻**：硬件原生支持 dispatchDim[0]=R 多 block，每 block 自动取 TMA 行的对应 tile，不需要
  kernel 读 blockIdx 指令。原因只是旧探针用 `--arg tma:...:WxR` 让 P3[1]=R。其他结论（字段编码、
  tick 表、c00/a00 静态分布、单 tile 指令语义）仍有效。
- u8 mul “异常”也已解决：b4 应为 `0x0e..0x11`（`0x00` 在 u8 上不是乘法）；f16/f32/u8 的 sub 已补齐。
