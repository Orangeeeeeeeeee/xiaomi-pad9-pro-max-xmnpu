# xmnpu 2x2 相位抽取 / 交错写回 tile 内核（kc-phase-io, task-8）

> 2026-12-18。为 FSR4 stage2/3 的 2x2 相位转换提供**全宽、稠密 f16** 的 tile 内核
> 与图编译器节点；不依赖 gather（K≤64 限制）。**2026-12-18 08:37 设备 root 恢复后
> `test_xmnpu_phase.py --verify` 真机 37/37 PASS**（含 mask/chunk/int/别名/chain；
> 首个 `deint_4x64x16` 真机排障见 §6.1）。

## 1. 语义与文件

| 文件 | 作用 |
|---|---|
| `tools/xmnpu_kernels_phase.py` | 由 stock `DemoAddKernel` 模板（`xmnpu_kernels_dense.DEMO_ADD_STOCK_WORDS`，112 词）替换 body（word 55..67）生成按 `(dir,W,C)` 特化的 512-lane 内核；`--selftest/--dump/--build` |
| `tools/xmnpu_phase.py` | 算子登记（`PHASE_OPS` 及别名）、解析 `phase_parse`、参数 `phase_args`、numpy 参考 `phase_ref`、**指令级 DSMEM 仿真** `simulate_kernel`、每图 ELF 命名/写出；`--selftest/--sim` |
| `tools/test_xmnpu_phase.py` | CPU 自测（仿真/图编译器 local）+ 真机逐字节对拍（37 例，含别名/链/边界形状） |
| `tools/xmnpu_graph_compiler.py` | 最小补丁：`phase_deint_f16` / `phase_int_f16`（含别名）节点、compile/interpret、`--emit-elf` 同时写 per-graph phase ELF |

算子（canonical → 别名）：

- `phase_deint_f16`（`phase_extract_f16`, `phase_deinterleave_f16`,
  `deinterleave_2x2_f16`, `dense_phase_deint_f16`）：
  输入 NHWC `[H,W,C]` f16 连续 → 输出 `[4][H/2][W/2][C]` f16 连续，
  4 个相位平面 `p = py*2 + px`（`py` 行对内奇偶、`px` 列奇偶）按 p=0..3 存放。
- `phase_int_f16`（`interleave_2x2_f16`, `dense_phase_int_f16`）：
  输入 `[4][H/2][W/2][C]` f16 → 输出 `[H,W,C]` f16，2x2 交织写回。

约束：`H` 任意偶数 ≥2；`W` 偶数 ≥2；`C ≥1`；`W*C ≤ 2048`（行对一整个
`2*W*C` 个 f16 = 8KB，必须放进单个 TMA 窗口）。`H/2` 只影响 dispatch 与描述符，
同一 ELF 的 body 与 H 无关。两方向互为精确逆操作（f16 原始位型逐字节保持，含 NaN/Inf）。
内核名：`PhaseDeintF16_W{W}_C{C}Kernel` / `PhaseIntF16_W{W}_C{C}Kernel`。

IR 节点：

```json
{"op": "phase_deint_f16", "in": ["x"], "out": "ph", "H": 32, "W": 64, "C": 16}
{"op": "phase_int_f16",  "in": ["ph"], "out": "y", "H": 32, "W": 64, "C": 16}
```

## 2. 相位映射（body 公式）

设 `Rrow = (W/2)*C`（每个相位平面的元素数），相位 p 的行对内基址
`base_p = (p//2)*W*C + (p%2)*C`；相位内元素 `t = x2*C + c`（x2∈[0,W/2), c∈[0,C)）。

```
pattern(t) = t + C * floor(t / C)        # t=(x2,c) -> 2*C*x2 + c
行对内像素索引 = base_p + pattern(t)
```
- deint：A(行对线性) 偏移 = `2*pattern(t)`；C(相位平面 `[p][t]`) 偏移 = `0x4000 + 2*(p*Rrow + t)`
- int  ：A(相位平面 `[p][t]`) 偏移 = `2*(p*Rrow + t)`；C(行对线性) 偏移 = `0x4000 + 2*(base_p + pattern(t))`

`floor(t/C)` 无整数除法指令，用 f32 RNE 技巧（经仿真验证，误差界
`0.75/C > f32 舍入误差`，C≤1024 全形状仿真通过）：

```
v0 = ramp(l)                      # 602/33 low=(1<<12)|(1<<8)|0, v1=0 -> 1B 步长 [0,1,2..]
v0 = v0 + v7(t0)                  # 602/14  (chunk 起点 t0 常量在 v7)
v8 = f32(v0)                      # 758/0b (low=0x100|src0, reg=8)
v8 = v8 * v3(1/C)                 # 602/00 f32 mul low=0x3108
v8 = v8 + v4(-0.5+0.25/C)         # 602/01 f32 add low=0x4108
v9 = s32_rne(v8)                  # 756/0c low=0x108 reg=9 -> floor(t/C)
v9 = v9 * v5(C)                   # 602/0e int32 mul low=0x5109
v0 = v0 + v9                      # 602/14 low=0x9100 -> pattern(t)
v0 = v0 + v0                      # 602/14 low=0x0100 -> 2*pattern(t) (f16 字节)
v0 = v0 + v10/11(byte_base)       # 602/14 low=0xA100 or 0xB100
```

## 3. TMA / 窗口约定（复用 dense 配方，真机 probe_p1..p4 已验证）

- 3 个 inline TMA 描述符参数 + 3×u32=0：A=in gid0，B=dummy gid1，C=out gid2
  （与 `xmnpu_kernels_dense` 相同的 6 参数布局；B 只占 arg1 窗口，body 不读它）。
- 每 block 搬运**一个行对**：`dispatch = H2 = H/2`（block index 映射 dim1 起点；
  `P3` box dim1=1 → 每 block 只取 dim1=b 那一行/段）。
  - 行对（rowpair）：`P1={2WC,H2,1}  P2={2WC,H2,1,1}  P3={2WC,1,1,1}`（f16，fmt=2）
  - 相位平面（phases）：`P1={Rrow,H2,4} P2={Rrow,H2,4,1} P3={Rrow,1,4,1}`（f16，fmt=2）
  - deint: A=rowpair, C=phases；int: A=phases, C=rowpair；B 恒为 rowpair dummy。
- 窗口基址：arg0 A 在 DSMEM `0x0000..0x2000`（8KB），arg2 C 在 `0x4000..0x6000`
  （与 dense 内核一致；A 偏移用字节偏移，`602/33` code0 → 1B 步长，f16 手动 ×2）。
- load/store 指令：`a00/50 low=0x02100000 reg=2`（T=0 → 偏移 v0，数据 v2）；
  load 后必须 `SYNC_TMA = 0xd60/01 b5l=4`；store 前插 `NOP`；body 末尾
  `SYNC7 = 0xd60/01 b5l=7` + `SYNC3 = 0xd60/02 b5l=3`（勿用 `A.sync()` 当 TMA 屏障）。
  多个 chunk/相位之间插 `A.sync()` 作为复用 v2 的屏障（与 dense i8→f32 一致）。
- ABI：`sreg=32, vreg=16, dsmem=128, control=0x2630, mode=0x18`；
  `.k_info=[0,0,7]`；`.k_arg` 6 inline（3 TMA + 3 u32）。
  vreg 分配：v1=0(dtype码)、v2=data、v3=1/C、v4=-0.5+ε、v5=C、v7=t0、
  v8/v9=floor 中间、v10/v11=字节基址常量、v13/v14/v15=掩码、v0=偏移向量。

## 4. 部分 chunk 掩码（Rrow 非 512 倍数；Rrow≤1024 → 最多 2 chunk）

当 `Rrow % 512 != 0` 时最后 chunk 有 `m = 512 - r` 个无效 lane（`r=Rrow-t0`）。
无效 lane 若不处理会：
1. C 侧写坏输出/其他相位（int 的 C 行对或 deint 的 C 相位）；
2. deint 的 A 偏移 `2*(base_p+pattern(l))` 在极端形状（如 `W=2,C=1000`,
   Rrow=1000, t0=512）可达 ~10KB，越出 8KB A 窗口。

处理：用 f32 RNE 生成 0/1 掩码 v14（`l<r→0, l≥r→1`），把无效 lane 的 v0
混合为目标 `scratch + 2*(l-r)`：`v0 += m*(target - v0)`（`602/0e` 乘、`602/1a`
int sub（srcA-srcB）、`602/14` 加）。

- C 侧 scratch = `0x4000 + 8*Rrow`（box 字节数 `B=8*Rrow` 之后到 0x6000 的余量，
  最大 `6*Rrow+2046 < 8192`，始终放得下），TMA 只拷贝 box 的 B 字节 → 不污染输出。
- deint A 侧 scratch = `0x2000 - 2*m`（A 窗口尾部、box 外；余量足够：`2m ≤ 8192-8Rrow`），
  读出的垃圾被 C 掩码丢弃。int A 侧偏移上界 8184 < 8192，无需掩码。

## 5. 仿真与本地自测（全部通过）

```
python3 tools/xmnpu_kernels_phase.py --selftest
  -> xmnpu_kernels_phase selftest: OK (112 template words, body chunks ok)
tools/mlvenv/bin/python tools/xmnpu_phase.py --selftest
  -> xmnpu_phase selftest: OK (sim==ref on 26 shapes, inverse+alias+ELF ok)
tools/mlvenv/bin/python tools/test_xmnpu_phase.py --selftest
  -> phase graph compiler local cases: OK (37 cases, 33 per-graph ELFs)
```

`simulate_kernel` 逐 block 建立 128KB DSMEM 数组（A 窗口/ C 窗口/ 0x4000 清零），
按 body 指令字逐条解释 `702/02, 602/33/14/00/01/0e/1a/1d/1f/31, 758/0b, 756/0c,
a00/a20` 并提取 box 字节，与 numpy `phase_ref` 逐字节比较。覆盖形状：
`(2,4,1),(4,6,3),(6,12,5),(8,16,8),(4,64,16),(2,128,4),(4,128,8),(2,2,1024),
(4,4,512),(2,126,8),(6,100,5),(2,2,1000),(6,100,14)`（含 Rrow=504/250/150 掩码、
Rrow=1024 两 chunk、W*C=2048 上限、A 侧越界掩码用例 `2x2x1000`）。

图编译器本地测试 37 例：deint 13 例 + int 11 例 + 5 条 roundtrip 链 + 2 条反向链
+ 别名/边界形状（`2x2x1000`、`6x100x14`、`4x512x4`、`2x1024x2`、`4x64x16`）。
`phase_elf` 每图按用到的 `(dir,W,C)` 集合命名 `phase_<md5[:8]>.elf`（无固定预编译）。

已生成样例 ELF：`artifacts/xmnpu/kernels/phase_4458d344.elf`
（deint+int W=64,C=16，4936 B，md5 `e5a346379a1ceb81a97ae5b9e266cabd`），与
`PH.elf_name({('deint',64,16):..,('int',64,16):..}) = phase_4458d344.elf` 一致。

## 6. 真机测试（2026-12-18 已通过 37/37）

设备 root 若丢失/锁屏，先恢复 KernelSU (su uid=0) 并唤醒；随后执行：

```
tools/mlvenv/bin/python tools/test_xmnpu_phase.py --verify            # 全 37 例
tools/mlvenv/bin/python tools/test_xmnpu_phase.py --verify --only deint_4x64x16
```

### 6.1 真机首测失败与根因（deint_4x64x16）

- 首测现象：`deint_4x64x16` RESULT 0/1，`y` 仅 8157/8192 字节被写、got/exp head
  不等（`59a0a746…` vs `59a094e2…`）。
- 根因：**body 中重复调用 `602/33` 生成 ramp 只有第一次有效**（与 probe60/61/62
  观察一致：第二次 `602/33` 不会重写 v0）。phase body 每个 phase 的
  `pattern_words/linear_words/mask_words` 都调 `602/33`，于是 load 用了 pattern
  偏移，而 store 的 v0 仍是从 pattern 值 `602/14` 自加/加基址派生出的
  `4*pattern(l)+0x4000`；输出 `exp[k]` 落到 word `2*pattern(k)`（前 16 元素
  got[2c]=exp[c]），E2E 对拍失败。
- 修复（`tools/xmnpu_kernels_phase.py`）：body 开头只调一次
  `movi_v(1,0); 602/33 reg0 low=0x1100`（v0=l），`A.sync()` 后
  `602/31 OR(v0,v0)` 保存到 `v12`；之后 pattern/linear/mask 需要的 ramp 一律用
  `ramp_copy(reg)=602/31 low=0xC10C (v12|v12)` 复制，再用 `602/14` 自加/加基址
  派生（`602/31` per-lane OR 不丢 lane）。
- 修复后：`--only deint_4x64x16` → RESULT 1/1 ✓；全量 `--verify` → **RESULT 37/37**
  （0 FAIL，约 1 分钟；每例经 `flock .devlock` 串行）。

真机流程与 `test_xmnpu_dense_cvt.py` 相同：每例 `GC.compile_graph` 生成 plan，
`PH.write_phase_elf` 写 per-graph `phase_*.elf`，adb push 到
`/data/local/tmp/fsr4_npu/xmnpu/phase`（runner `--elf-dir ..`），
`su -c "{ flock -x 0; cd ...; LD_LIBRARY_PATH=... timeout 20 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. ...; } 0< /data/local/tmp/fsr4_npu/.devlock"`
运行，pull 输出与 `interpret` 逐字节比对（含 0x55 尾部）。

首个真机 PASS 后须补跑既有回归（设备串行）：`test_xmnpu_dense_cvt.py --verify`
（24/24）、`test_xmnpu_conv_graph.py`（12/12）、`test_xmnpu_gather_graph.py`、
`test_xmnpu_onnx_gather.py`（12/12）、`test_xmnpu_onnx_qconv.py`（19/19）、
`test_xmnpu_onnx_conv.py`（9/9）、`test_xmnpu_onnx_groupconv.py`（8/8）。

## 7. 风险 / 未决

1. **真机已验证（37/37）**：含 partial-lane 掩码、Rrow>512 两 chunk、int、别名、
   int→deint / deint→int 链与 roundtrip（f16 原始位型含 NaN/Inf 逐字节保持）。
   真机教训：`602/33` ramp 生成在一个 body 内只能用一次（第一次），后续必须用
   `602/31` 复制/`602/14` 派生（§6.1）；模板中 prologue 的 w55/w56 已由 body 开头
   的 `movi_v(1,0)+602/33 reg0` 接管（v1 置 0 覆盖 prologue，属预期）。
2. `W*C ≤ 2048`（行对 box 8KB 窗口）；更宽形状需按行/列拆多节点或 kernel 改造
   （例如 tile 列分块 + C 偏移拼装）。
3. 仅 f16；可选 dense i8 ReLU/clamp 未实现（task-8 可选项目，可复用 `xmnpu_kernels_dense`
   的 758/09 + 602/1d/1f clamp 配方另加内核）。
4. 设备共享锁：`/data/local/tmp/fsr4_npu/.devlock`，与 kc-conv/kc-elem 串行。
5. `tools/xmnpu_graph_compiler.py` 为并行编辑文件；本次只加了 PHASE 相关
   最小 hunk（import/collect/cfg/节点/interpret/--emit-elf），未触碰 elem/dense/quant 块。
