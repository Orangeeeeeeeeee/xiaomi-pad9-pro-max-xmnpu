# xmnpu f16 标量广播/截断内核（kc-asm task-44）

2026-12-21。为 P1 五模型补充 f16 逐点广播/截断内核：`tile_clip_f16`、`tile_add_bcast_f16`、
`tile_mul_bcast_f16`。三个内核打包在一个固定 ELF `artifacts/xmnpu/kernels/bcast_f16.elf`，
本地 NumPy 参考逐位一致 + 真机 12/12 逐字节一致。**per-channel 广播（b/C）本版未原生支持**，
见 §6（无 lane shuffle / 无已验证 zero-stride TMA 字段，GC 明确拒绝并保留上层物化 fallback）。

## 1. 交付物

| 文件 | 说明 |
| --- | --- |
| `tools/xmnpu_kernels_bcast.py` | 内核生成器/ELF 构建/参数字节→f16 编码/NumPy 参考；`--selftest` 可用 |
| `artifacts/xmnpu/kernels/bcast_f16.elf` | 固定 ELF：5328 B，md5 `0ef912215a7d5e31ace5acf5ec3a50e9`，sha256 `5b6e4d8716639b80f82175ed87b7053b02f7722eed84237cf4ba732136d8fa7f`；3 个 kernel 符号 |
| `tools/test_xmnpu_bcast.py` | 16 个本地用例 + 12 个真机用例 + per-channel 拒绝用例；`--local-only`/`--verify`/`--only` |
| `tools/xmnpu_graph_compiler.py` | 最小 hunk：`import xmnpu_kernels_bcast`/`BCAST_OPS`/`_bcast_info`/compile/interpret 分支；未与 kc-elem layout 展开段重叠 |
| `notes/xmnpu-bcast.md` | 本文 |

内核符号：`TileClipF16Kernel`、`TileAddBcastF16Kernel`、`TileMulBcastF16Kernel`。
`xmnpu_guard` 已把新 sha256 加入 `REVIEWED_P1_ELF_SHA256`（`notes/xmnpu-guard.md` §9.11）；
`preflight --allow-waiver` 全部 PASS（仅既有 policy 类 `ISA_CTRL_UNVERIFIED` d4c/06 x6、
`ISA_SYNC_UNVERIFIED` x27，共 33 waived，0 未豁免）。

### 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_kernels_bcast.py --selftest
tools/mlvenv/bin/python tools/xmnpu_kernels_bcast.py --write   # 重写固定 ELF（应得到同一 sha256）
tools/mlvenv/bin/python tools/test_xmnpu_bcast.py --local-only  # LOCAL PASS (16 cases)
tools/mlvenv/bin/python tools/test_xmnpu_bcast.py --verify      # 本地 16 + 真机 12/12 PASS
```

真机由测试脚本自动执行：本地生成 plan → `tools/xmnpu_preflight.py --allow-waiver --summary` →
`adb push` plan/ELF → `su -c` 持 `/data/local/tmp/fsr4_npu/.devlock`（flock）、带 `timeout` →
`xmnpu_kgraph_run` → 回拉 out 文件逐字节比对本地参考。设备 `192.168.233.158:5555`。

## 2. 节点字段 / GC 接入

节点均来自连续 NHWC/1D 物理 buffer（元素单位 `len`；GC 只做线性、连续、f16 语义）：

```python
# 截断：y = min(max(x, lo), hi)，lo/hi 省略 = -inf/+inf；单边/双边均可
{"op": "tile_clip_f16", "in": ["x"], "out": "y", "len": 1024,
 "lo": 0.0, "hi": 6.0}                 # 可省略 lo 或 hi

# 标量加：y = f16(f32(x) + f32(f16(scalar)))
{"op": "tile_add_bcast_f16", "in": ["x"], "out": "y", "len": 513, "scalar": 0.1}

# 标量乘：y = f16(f32(x) * f32(f16(scalar)))
{"op": "tile_mul_bcast_f16", "in": ["x"], "out": "y", "len": 513, "scalar": -0.01}
```

- `lo`、`hi`、`scalar` 在编译/解释期先按 IEEE binary16 RNE 舍入（溢出到 ±inf），再升 f32 作为
  立即数传入内核 u32 slot6/slot7（低 32 位 f32 位型）。`tile_clip_f16` 省略的边界传 ±inf；
  add/mul 的 slot7 传 0（不使用）。
- GC 支持输入字段 `in` 或 `a`，`out` 必填，`len` 由 `_layout` 解析；`len` 可为非 512 倍数，
  实际 launch `R = ceil(len/512)`、dispatch=R、block=512。
- **输出 buffer 容量必须为 `R*512` 个 f16（= R*1024 字节）**：内核按 512-lane tile 读写，
  末尾块超出 `len` 的元素读入为 0、写回 0 padding；消费方只看前 `len` 个 f16。
- 单输入连续 buffer `< 2^32` 字节、单节点 `R >= 1`；`len >= 1`。
- 显式拒绝（`SystemExit`，清晰信息）：
  `tile_add_bcast_f16`/`tile_mul_bcast_f16` 带 `b`/`b_in`/`C`（per-channel），
  或缺少 `scalar`；`tile_clip_f16` 缺输入/out；未知 `BCAST_OPS`。

GC 集成点（写入时行号，后续可能随其他代理修改）：

- `tools/xmnpu_graph_compiler.py:48` import；`:82-89` 注释与 `BCAST_OPS`；
  `:469-501` `_bcast_info`（解析/校验/f16 常量编码）；
  `:872-...` `compile_graph` 分支（固定 ELF 名 `bcast_f16.elf`，3 个 TMA 描述符
  `tma:x:2:0` / `tma:x:2:1` / `tma:y:2:2`，均 `P1={512,1,1}, P2={512,1,1,1}, P3={512,1,1,1}`，
  3 个 u32 参数 = lo/scalar、hi、0；`block=512 dispatch=R traversal=0 shared=0x20000`）；
  `:1240-1251` `interpret` 分支（调用 `BC.f16_bits`/`clip_ref`/`add_bcast_ref`/`mul_bcast_ref`）。
- 与 kc-elem 的 layout/LO 展开段（`compile_graph` 里 LO 后 PL 处）无重叠：BCAST 分支在
  普通逐点/处理段，不修改 LO/PL 行。

## 3. ISA / 编码配方（已真机确认）

ELF 结构：每个内核 = `pre_prologue` + stock `DemoAddKernel` 前 55 words + 自定义 body +
stock 后缀（words 68..97，含 TMA sync/store/循环尾/EXIT）+ NOP 填充到 128B 整数倍。
ABI：`A.make_abi(32, 16, 128, control_raw=0x2630, mode_raw=0x18)`；
`INFO = struct.pack("<III", 0, 0, 7)`；
`ARG = A.make_arg_raw([0x300, 0x302, 0x304, 0x206, 0x207, 0x208])`
（slot0/2/4 = TMA A/B/C 描述符，slot6/7/8 = u32 参数）。模板首指令前硬件把 slot0..7 预载到 s0..s7。

| 功能 | 编码 |
| --- | --- |
| f16 / f32 标量→vreg 广播 | `movi_v(reg, imm32)` = `702/02`（imm32 写入所有 lane 的 32 位寄存器；f16 ALU 读低 16 位，故 f16 常数取 f16 位型的 f32 展开，高 16 位通常为 0） |
| 常量存 sreg | `movi_s(reg, imm32)` = `d20/01`；特殊 sreg 用 `movi_s_short`；**不要写 s0..s15 里模板要用的状态**（见 §4） |
| 向量 f32 ALU | `0x602`，`low = (srcB<<12) | (mode<<8) | srcA`，`b4`: `00` MUL、`01` ADD、`02` MIN、`03` MAX；mode=1=vreg, mode=0=sreg |
| 向量 f16 ALU | `0x600`，同 b4（00 MUL / 01 ADD / 02 MIN / 03 MAX） |
| f16→f32 | `0x758/02`，`low = 0x100 | src` |
| f32→f16（RNE，低16位） | `0x744/0c`，`low = 0x100 | src` |
| lane 索引 ramp | `movi_v(0, 2)`；`0x602/33 low=0x1100`（`movi_v(1,1)`）→ v0 = 2i (f16 下标)；存偏移 `ramp + 0x4000`（C 描述符 1024B/512 lanes） |
| 输入加载/TMA | `0xA00 b4=0x50` f16 load（`low = 0x02100000 | (T<<12)`），`b5l=0`；body 以 stock `SYNC_TMA` 开始（`0xD60/01 reg0`），末尾 `SYNC7` (`b5l=7`)、`SYNC3` (`b5l=3`) |
| 输出写回 | `0xA20 b4=0x50` f16 store，`low = 0x02100000 | (T<<12)` |

三个 body 共用流程（`A`=TMA0 输入，`B`=TMA1 未使用，`C`=TMA2 输出）：
1. `SYNC_TMA`；ramp 生成 v0；f16 load A→v1；`758/02`→v2 (f32 对齐索引 i)。
2. 用 f32 的 `602/02`(MIN) / `602/03`(MAX) 做 clip（先 MIN 后 MAX，或按参考 NaN/顺序；
   见 §5），或 `602/00`(MUL) / `602/01`(ADD) 对 `v2` 与广播常数 `v3`（`movi_v(3, c32)`）计算。
3. `744/0c` f32→f16，`602/14` 加输出字节偏移 `0x4000`，f16 store C。
4. `SYNC7` + `SYNC3` 收尾（stock 后缀提供循环尾/EXIT）。

参数传递（runtime u32）：
- slot6 → `s6`，slot7 → `s7`，slot8 → `s8`，模板从 s6/s7 读取。
- `pre_prologue` 用 `602/14 mode=0` 把 `s6`/`s7` 搬进 `v13`/`v14` 保存，随后**必须
  `movi_s(6,0); movi_s(7,0); sync`** 恢复模板期望的 s6/s7 初始零值（exact_clip / add / mul
  都遵此；`v13` 存放 lo/scalar 的 f32 位型、`v14` 存放 hi，body 用 `movi_v` 拷贝到工作 vreg）。
- 模板要求 slot4 的 u64 len=512（`len` 参数以字节放 slot4 高位 32 位=0，否则 StreamSync=14 挂死），
  `slot0/2/4` 为 64B TMA 描述符结构（type=1），其内部已由 plan 的 `tma:...` 展开。

## 4. 根因记录：s6/s7 低 16 位污染（重要教训）

- 第一版（sha `44155f20…`）只在 pre_prologue 保存 s6/s7→v13/v14，**没有**把 s6/s7 清零。
  真机结果呈怪异模式：`add/mul` 的标量 f32 位型低 16 位非零时输出全 0；`scalar=0.5`
  (`0x3f000000` low16=0) 却正确；clip `lo=0.1` 输出恒 0.1、`hi=6.1` 存在时行为异常等。
- 根源：stock `DemoAddKernel` prefix 在 word13/17 处（word18 的 `movi_s6,8` 之前）使用 s6
  作为 TMA 状态/参数；runtime slot6 的 f32 位型（如 0.1 的 0x3dcccccd）覆盖了 s6 低 16 位，
  模板将其当作控制量，导致 TMA/流水异常。用旧 ELF 构造 `tile_add_bcast`/`clip` 探针得到
  “low16(slot6)!=0 → x 被读成 0”的精确相关性；并用 `fmaF32Kernel`（`asm_param.elf`，VMEM
  load/store，同样 pre_prologue 保存 s6 但模板不用 s6）验证标量传递+ALU 本身正确
  （`scalar=0.1` 输出 1.6 等全部逐字节匹配）。
- 修复：`_presave` 在把 s6/s7 保存到 v13/v14 后立即 `movi_s(6,0); movi_s(7,0); sync`，
  恢复模板假设的初始 s0..s7 状态；重建 ELF → 新 sha `5b6e4d87…`，全部 12 真机用例通过。
- 其他踩坑：`make_arg` 的 u32 inline 约定（slot_word=0x1002+(slot<<8)）不可写成
  `0x206` 以外的 slot 布局；TMA 必须是 `tma:buf:fmt:gid:P1:P2:P3` 六段显式格式
  （core 的 `build_tma_desc` 要求 P1/P2/P3 各 4 项；`fmt=2` f16）；f16 常量必须先转
  `f16_u32` 再传 u32（直接传 f32 会与参考/硬件不一致）。

## 5. 数值语义与参考

- 所有 `f16` 加减截断在主机参考中按 NumPy `float16`（IEEE RNE）逐元素运算，内核用 f32 ALU
  计算后 `744/0c` 转 f16（RNE）；对有限数、±inf、0、-0 与 NumPy 逐位一致。
- `tile_clip_f16`：参考 `y = minimum(maximum(x, f16(lo)), f16(hi))`（先 max 后 min，与参考
  `np.minimum(np.maximum(...))` 一致；输入含 ±inf 的 clip_0_6 真机通过）。NaN 输入未包含在
  当前 5 模型约定中（`notes/xmnpu-bcast.md` 限制；后续若需 NaN 传播可在 NaN 探针后明确）。
- `tile_add_bcast_f16` / `tile_mul_bcast_f16`：`scalar` 先 f16 RNE，再 f32 运算，
  `f16(f32(x) op f32(f16(scalar)))`；运算符按硬件 f32 `602/01`、`602/00`，再由 `744/0c`
  舍入；空/非 512 倍数长度用 0 填充，输出前 `len` f16 与参考逐字节比较。
- 形状约束：1D 连续 `len` 任意 ≥1；`R=ceil(len/512)`；最大 R 受 TMA/descriptor 参数限制
  （plan 生成阶段已限制 `len` 合理范围；R 可达数千，已测 1024/513/tail 1/33/511/512/1023）。

## 6. 限制与 per-channel 说明

- **未原生支持 per-channel**（`b`+`C`）：bcast 内核只有单标量操作数。检查过：
  - TMA 描述符 64B 的 p1/p2/p3 是 shape/box/global 维度字段，没有独立 stride/广播字段；
    零 stride 会触发 guard `PLAN_TMA_ZERO_DIM` 且无硬件证据（`notes/xmnpu-multiblock.md`、
    `notes/xmnpu-isa-*` 记录 p3[1] 必须为 1、p3[0]=box 宽度）；没有安全的 TMA 广播通道。
  - ISA 未发现 lane shuffle/permute 指令；VMEM `0x800/0x820` 是单元素（每指令 1 元素）
    搬运、不会逐 lane gather，且 VA/地址受 sreg 限制，不能做 512-lane 通道重复。
  - 让块宽度 W=C 会把 512 lane 利用率降到 C/512（C=16 时 32× 变慢/巨大 dispatch），
    且 C>512（如 1280/1008 分类头）不可行；不作为通用方案。
- 因此 GC 对 `b`/`C` 明确 `SystemExit`；kc-ir lowering 的 conv bias per-channel 走其既有
  full-buffer 物化 + `tile_add_f16`（或 elem_affine_f32）fallback。`tile_mul_bcast_f16`
  标量版可用于 GAP `1/49`/LeakyRelu alpha 等标量常量，省掉 full-buffer 常量物化。
- 支持能力边界：仅连续 buffer、f16、单节点输出；不做类型转换/stride/batch 广播；
  输出需按 `R*512*2` 字节分配，消费方只读前 `len*2` 字节。

## 7. 测试证据（2026-12-21 15:22 全量 `--verify`）

本地 `LOCAL PASS (16 cases)` + per-channel rejection OK；preflight 每计划均
`PASS strict=True allow_waiver=True unwaived_errors=0 unwaived_warnings=0 waived=33`。
真机 12/12（每例运行约 0.09–0.11s，`xmnpu_kgraph_run` 持锁/超时）：

| 用例 | 节点/参数 | len | 输出字节 | md5 | fnv64 |
| --- | --- | ---: | ---: | --- | --- |
| clip_0_6 | clip lo=0 hi=6 | 1024 | 2048 | `6ece270275f2d2dc83566a7abee8d6c7` | `cf0d98f33d28bb5c` |
| clip_relu_lo0 | clip lo=0（无 hi） | 513 | 1026 | `98643552fbdd76720e5e9682c0651567` | `21b7ee7539be16bd` |
| clip_hi6 | clip hi=6（无 lo） | 128 | 256 | `a976b1a90b48057f855fb8d8f9a2cdc4` | `bd2323737f1d23b2` |
| clip_identity | clip ±inf | 7 | 14 | `4fda382a50ae98da5cf712c44d652dd9` | `c671e6e92dba1f5f` |
| clip_mixed_0p1_6p1 | clip 0.1..6.1（低16非零） | 1024 | 2048 | `0b60696e9d54e4a055f40230377905f0` | `35b757ae0f02a215` |
| clip_neg_band | clip -2.5..-0.25 | 513 | 1026 | `2e4b19027408d704a9a5cd5b5cbfbce5` | `7ee50c0fc182c2dc` |
| add_scalar_0p5 | add 0.5 | 1024 | 2048 | `b38c92a79e42540082f7c0fe09e07077` | `96eddc709a766910` |
| add_scalar_0p1 | add 0.1（低16非零） | 513 | 1026 | `f1329ff2edcf00f54b51976c926b96f4` | `7d45eb80d827f2c6` |
| mul_scalar_inv49 | mul 1/49 | 1024 | 2048 | `ff9db5a2573617fe90d6a2661d64fa2b` | `ef3ccdfcab902224` |
| mul_scalar_neg | mul -0.01 | 513 | 1026 | `26e5929a5d5031972d1716cdf9690e29` | `ef5f3939427a6007` |
| tail_len33 | clip 0..6, tail 33 | 33 | 66 | `01df4438dc94a817d5848ed54bf7b7a7` | `f13b6e7e797eb2cb` |
| chain_clip_add_mul | clip→add→mul 链 | 1000 | 2000 | `58aeecb869231be01b6ca37a4ef478f4` | `f5c0d25256ed4364` |

（`--only` 可单例复跑；脚本自动对每个 node 构造 plan 并比对本地参考与真机输出逐字节一致。）

## 8. 未决 / 后续

- per-channel 原生广播需要新的 ISA 能力（lane gather/shuffle 或经硬件验证的 stride=0 TMA
  语义）；当前推荐继续用 full-buffer fallback（kc-ir 已确认可接受，待其按新字段切换标量/截断）。
- 若后续模型出现 NaN 输入/NaN clamping 语义，需要新增 NaN 行为探针（当前 5 模型约定无 NaN）。
- 4.0.2 fp8/full 链、pooling 等既有设备测试未改动共享内核/基线 ELF；本次只新增 `bcast_f16.elf`
  与 GC 小 hunk。
