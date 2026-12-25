# xmnpu P1 — LayerNorm host lowering（通道轴 ReduceMean + 非恒定广播）

状态：2026-12-25（ice/ln-lowering，baseline main 6778e1b）。**主机/离线 lowering + interpret 验证**；不含设备/NPU、不改 importer/guard/默认行为/ELF。

## 目标（本轮）

补齐标准 LayerNorm（axis=-1 / channel 轴）端到端 host lowering 的两大缺口（通用、最小增量，不做 LayerNorm 专用 hack）：

1. `ReduceMean` 支持通道轴（rank>=2 最后一维/C 轴，keepdims 0/1）归约。
2. 元素级 lowering（Add/Sub/Mul/Max/Min/Div）支持**非恒定操作数**的广播（如 `x[N,C]` 与 `mean[1,C]`；`Scale/B` 可广播）。

同时补上 LayerNorm 典型图所需的 `Pow`（const exponent）/`Sqrt`（f32 rsqrt）/`Div` 非恒定正分母路径（均复用现有 tile/dense/IR 原语，无新 ELF）。

## 改动文件

- `tools/xmnpu_lowering.py` — ReduceMean 通道轴路径 + 非恒定广播 materialize + Div/Pow/Sqrt lowering + `LOWERING_OPS` 表补全。
- `tools/test_xmnpu_lowering.py` — 新增通道轴 ReduceMean / 非恒定广播 / LayerNorm-like 端到端图用例；将两条旧“缺口诊断”断言更新为新支持行为（见下）。
- `notes/xmnpu-p1-layernorm-lowering.md` — 本笔记。

未改：`tools/xmnpu_onnx_importer.py`、guard/阈值、设备路径、runner、任何 ELF/内核二进制。

## 支持范围（本轮新增）

### 1) ReduceMean channel-axis（复用 `xops.reduce`，无新 ELF）

| rank | 逻辑轴 | keepdims | 物理语义 | 说明 |
|---|---:|---:|---|---|
| 4 `[N,C,H,W]` | axis=1/-3（C） | 1 | outer=`N*H*W`，D=`C`，inner=1；按标量行归约后 repack 回 `[N,H,W,align(1)]` | 先把 NHWC 物理 `[N,H,W,Cp]` 按行 compact 到 `[outer,D]`（仅当 `D!=Cp`，避免 pad 通道污染）；归约到 tmp 标量行缓冲，再 copy2d 扩展为输出物理通道 pad。 |
| 3 `[N,L,C]` | axis=2/-1（C） | 1 | outer=`N*L`，D=`C`，inner=1；repack 回 `[N,L,align(1)]` | 同上 compact+repack。 |
| 3 `[N,L,C]` | axis=2/-1（C） | 0 | outer=`N*L`，D=`C`，inner=1；repack 为 rank-2 `[N,L]`（`Cp=align(L)`） | 结果去掉 channel 维后按 rank-2 `[N,L]` 存储。 |
| 2 `[N,C]` | axis=1/-1（C） | 1 | outer=`N`，D=`C`，inner=1；repack 回 `[N,align(1)]` | 同上。 |

约束/拒绝（结构化 `E_LOWERING`）：
- `keepdims` 仅 0/1。
- rank-2 channel-axis `keepdims=0` **拒绝**（会产生 rank-1 逻辑输出，当前 lowering 无 rank-1 carrier/io_layout；rank-3 keepdims=0 可降为 rank-2）。
- rank-4 channel-axis `keepdims=0` **拒绝**（无原生 `[N,H,W]` carrier；避免隐式 reshape hack）。
- `ReduceProd` 在 `C!=Cp`（存在通道 padding）时拒绝 channel-axis（padding 零会污染乘积）；Mean/Sum/Max/Min 不受影响（已 compact 到真实 D）。
- 仍要求 `inner==1` 或 `inner%8==0` 且 `<=MAX_DIM`（复用现有 reduce 内核约束）；channel-axis 路径 inner=1。
- 非 f16 仍按既有约束拒绝。

### 2) 非恒定 elementwise 广播（复用 copy2d materialize，无 stride-0 TMA）

当二元 elementwise 操作数形状与输出不一致，但满足同 rank、按维度 `1` 或相等的可广播条件时，将非恒定源通过 `copy2d` materialize 成输出形状的临时 buffer（不改 TMA/内核）：

- rank-2: `[1,C]->[N,C]`、`[N,1]->[N,C]`
- rank-3: `[1,1,C]/[1,L,C]/[N,1,C]/[N,L,1] -> [N,L,C]`
- rank-4 (NCHW 逻辑): `[1,C,1,1]/[N,C,1,1]/[1,1,1,1] -> [N,C,H,W]`（按 channel block 复制）

不支持的广播模式返回带 shape 明细的 `E_LOWERING`（不静默错算）。

### 3) LayerNorm 所需 elementwise 补齐（通用原语）

- `Pow`：仅支持**常量指数** `0/1/2`（`y=1` / `y=x` / `y=x*x`，f16 tile_mul）；其它指数 `E_LOWERING`。
- `Sqrt`：f32 `rsqrt`（几何分段初值）+ 6 次 Newton 迭代，再取倒数得到 sqrt；输入 clamp 到 `[1e-6, 65504]`（避免 NaN/Inf；对 LN `var+eps` 的非负输入语义合理）。**限制**：不把真实负输入置零/NaN（见“限制”）。
- `Div`：保留原“常量分母 fast path”（`1/c` 广播）; 新增非恒定/广播分母通用路径：`a * rsqrt(clamp(b,1e-6,65504))^2`（f32）。**假设分母为正**（覆盖 LN `x/sqrt(var+eps)`）；非正分母不是本轮目标语义。

## 数值/精度（实测，主机 interpret）

测试命令产生的实际最大绝对误差（f16 参考/解释器路径）：

- `reducemean_c_rank2_keep1`（[2,5] axis=1 keepdims=1）：`max_abs=0.0`
- `reducemean_c_rank3_keep1`（[2,3,5] axis=2 keepdims=1）：`max_abs=0.0`
- `reducemean_c_rank3_keep0`（[2,3,5] axis=-1 keepdims=0）：`max_abs=0.0`
- `reducemean_c_rank4_keep1`（[1,5,2,2] axis=1 keepdims=1）：`max_abs=0.0`
- `broadcast_r2_1c_add`：`<=1e-3`（测试阈值；f16）
- `broadcast_r2_n1_mul`：`<=1e-3`
- `broadcast_r4_c_sub`（[1,3,1,1] vs [2,3,4,4]）：`<=2e-3`
- `layernorm_like_r2_accuracy`（ReduceMean/Sub/Pow/ReduceMean/Add/Sqrt/Div/Mul/Add，N=2,C=5）：`max_abs <= 5e-2`（阈值放宽；f16 mean/var/rsqrt/div/affine 累积误差，能抓住错轴/错广播的 O(0.1+) 回归）
- `layernorm_like_r3_accuracy`（[2,3,4] transformer 形状）：`max_abs <= 6e-2`

说明：解释器/pack-unpack 按 f16 存储（`pack_input`/`unpack_output` 为 f16），图内 f32 中间值通过既有 dense convert 往返；`Cast` 在 lowering 中对 f16<->f32 是 alias（内部计算始终 f16）——这是现有行为，本轮未改变。

## 测试 / 复现

```bash
cd /tmp/free_eval/ice_ln_lower
mkdir -p /tmp/free_eval/lead_ln_lower
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python -u tools/test_xmnpu_lowering.py 2>&1 | tee /tmp/free_eval/lead_ln_lower/test_xmnpu_lowering.log
```

结果（2026-12-25，本机）：`SUMMARY 302 passed, 0 failed`（日志：`/tmp/free_eval/lead_ln_lower/test_xmnpu_lowering.log`）。

相对 baseline 291/291：原有用例全部保持通过；新增 11 个 LayerNorm/broadcast/reduce 用例；另有 2 个既有“缺口诊断”用例按能力扩展更新为正向支持断言：
- `max_nonconst_broadcast_diag` -> `max_nonconst_broadcast_supported`（`[1,C,1,1]+[N,C,H,W]` Max 广播现在支持）
- `reduce_nc_channel_diag` -> `reduce_nc_channel_supported`（rank-2 channel-axis ReduceMean keepdims=1 现在支持）

## 限制 / 未实现（如实）

- 未接入 ONNX importer 的 LayerNorm 节点分解/融合（按指令由另一子代理负责；本轮不改 importer）。本轮用手工 IR/ONNX 子图（ReduceMean/Sub/Pow/Add/Sqrt/Div/Mul/Add）验证端到端 lowering。
- rank-2 channel-axis ReduceMean `keepdims=0` 不支持（无 rank-1 carrier）；rank-4 channel-axis `keepdims=0` 不支持（无 `[N,H,W]` carrier）。
- `ReduceProd` channel-axis 在 `C!=Cp` 时拒绝（padding 零会污染乘积）；如需可后续加 mask/compact 语义，但本轮未做。
- `Div` 非恒定分母路径按“正分母”假设实现（LN `var+eps` 满足）；对负分母不保证数学语义（会 clamp）。
- `Sqrt` 对负输入不产生 NaN 而是 clamp 后 sqrt（LN 场景可接受）；非 LN 的严格负数语义未覆盖。
- `Pow` 仅 const exponent 0/1/2。
- 非恒定广播仅覆盖上述 rank2/3/4 常见模式；其它广播形状显式 `E_LOWERING`。
- 未做真机/NPU 验证（设备约束）；未引入新 ELF/未改 guard。
