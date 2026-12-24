# P1 HardSigmoid/HardSwish 主机 lowering（Round 43，仅主机/离线）

- 日期：2026-12-25
- 范围：`tools/xmnpu_lowering.py` 新增 HardSigmoid/HardSwish 图 lowering、`LOWERING_OPS` 条目、
  dispatch 与不支持提示；`tools/test_xmnpu_lowering.py` 新增 5 个检查（248→**253**）。
  **未改 importer/IR/passes/`xmnpu_ops`/内核/ELF/guard/preflight；未触设备/ADB、无新 plan/ELF、未真机**。
- 复核：free-beam 只读复核 **PASS**（`/tmp/free_eval/beam_r43/review.md`；未使用 iceman）。
- 基线：本地提交 `444c8ce`（Round 42）；本轮改动尚未提交时完成验证。

## 1. 结论

P1 lowering 现在支持 ONNX importer 已接受的两个一元激活：

- `HardSigmoid(x) = clip(alpha*x + beta, 0, 1)`（默认 alpha=0.2、beta=0.5）；
- `HardSwish(x) = x * clip(x/6 + 0.5, 0, 1)`。

内部按 f32 计算，最后只做一次 `dense_f32_f16` 得到 P1 约定的 f16 物理缓冲。支持 rank-4
逻辑 NCHW 与逻辑 NHWC（`[N,H,W,C]`，物理 `[N,H,W,Cp]`）、rank-3 NLC、rank-2 NC。实现完全复用
现有 `dense_f16_f32`/`dense_f32_f16`/`tile_*_f32`/`tile_max_f16`/`tile_min_f16` 原语，**没有新增
`xmnpu_ops` 内核或 ELF**，也不是真机结论。

## 2. 实现（`tools/xmnpu_lowering.py`）

1. `_f32_activation_layout`（当前 line 1855）统一解析布局并校验：
   - rank-4：若输入 ready 带 `nhwc=True`，按 `[N,H,W,C]` 解释输出逻辑 shape，校验输入
     `rank/N/H/W/C/Cp` 与 `logical_shape`；否则按 NCHW 走 `_operand_ready_same(..., Cp)`；
   - rank-3 NLC `[N,L,C]`；rank-2 NC `[N,C]`；
   - 返回 `rows` 与 `n_el=rows*Cp`，空张量（`n_el<=0`）报 `E_LOWERING`，不支持 rank（如 1/5）
     同样结构化拒绝。rank-4 分支在进入 NCHW 前已按 `r0.get("nhwc")` 分流，NCHW 分支只接收
     不带 `nhwc` 标记的 ready。
2. `_ready_after_f32_activation`（line 1918）：输出 ready 元数据保持 `nhwc` 标记（NHWC 链可继续
   零拷贝走 Transpose 视图），rank-3 带 `L`，统一记录逻辑 shape。
3. `_full_f32`（line 1930）：把标量或通道向量（长度 `Cp`）平铺为全长 f32 常量；全零走
   `_zero_buf(4*n_el)`；非零走 `_hex_buf` 缓存。
4. `_lower_hardsigmoid`（line 1946）：
   - `alpha`/`beta` 构造成长度 `Cp` 的通道向量，**`C..Cp-1` 置 0**，保证 padded channels 的
     f(0)=0（否则 `beta!=0` 会破坏下游物理布局的零填充不变量）；
   - f16→f32 dense、`tile_mul_f32(x32, alpha_full)`、`tile_add_f32(..., beta_full)`、
     f32→f16 dense，再用 `tile_max_f16`/`tile_min_f16` 夹到 `[0,1]` 写入输出。
   - 统计：每个节点 +2 `dense_cvt`、+4 `tile_ops`。
5. `_lower_hardswish`（line 1981）：
   - f32 按定义计算 `x *= 1/6`、`+0.5`、`max(0)`、`min(1)`，再 `x * h`，最后单次
     `dense_f32_f16` 输出；常量 `inv6/0.5/1.0` 为全长 f32 向量、0 用 `_zero_buf` 零缓冲；
   - 统计：每个节点 +2 `dense_cvt`、+5 `tile_ops`；padded 输入通道为 0 → padded 输出保持 0。
6. `LOWERING_OPS` 增加 `HardSigmoid`/`HardSwish` 条目（line 183–184）；dispatch 在
   `LeakyRelu` 之后（line 4660/4663）；不支持提示补入这两个 op；模块 docstring 同步说明。

## 3. 测试与复核

`tools/test_xmnpu_lowering.py`（line 2040 起）新增检查：

- `hard_activations_r4_accuracy`：rank-4 NCHW `[1,3,2,4]`，默认 attrs，对比以 f16 量化输入为输入的
  f32 参考再转 f16，误差门限 2e-3；`hard_activations_r4_stats` 检查 `tile_ops>=9`、
  `dense_cvt==4`；`hard_activations_in_ops_table` 检查 ops 表键存在。
- `hard_activations_r3_r2_accuracy`：自定义 `alpha=0.25, beta=-0.1`、rank-3 NLC `[2,3,5]` 与
  rank-2 NC `[3,5]`。
- `hard_activations_nhwc_chain_accuracy`：`Transpose [0,2,3,1]` → HardSwish/HardSigmoid →
  `Transpose [0,3,1,2]`，确认 NHWC 元数据传播及数值正确。

验证结果：

- `PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py`：通过。
- `PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py`：
  **253 passed, 0 failed**（日志 `/tmp/hard_act_lower.log`）。
- 本机附加探针（未入库）：C=3/5/7/17 的 physical 输出缓冲 padded channels 实测全为 0.0；
  `tile_backend="tileir"` 时同一 HardSwish→HardSigmoid 链仍误差 0.0（激活本身使用 legacy 原语）。
- free-beam 只读复核 PASS（报告 `/tmp/free_eval/beam_r43/review.md`，独立探针
  `/tmp/free_eval/beam_r43/probe_hard.py`）：
  - lowering 253/253；24 个 rank-4 NCHW（C∈{1,3,5,7,16,17}、4 组 alpha/beta）、较大用例、
    rank-3 NLC、rank-2 NC、NHWC 链误差均为 0.0；
  - NHWC 链 emitted 13 nodes、copy2d/transpose 节点 0（零拷贝视图路径）；
  - 空张量 `(1,3,0,4)` 与 rank-1 `(4,)` 被 `E_LOWERING` 拒绝；C=5 padded channels 全 0.0；
  - 代码审计确认掩码、f32 计算/单次 f16 输出、`_full_f32` 平铺正确。
  - 非阻断建议：NCHW 分支额外显式拒绝 `nhwc=True`。经核对，当前 rank-4 分支已在进入 NCHW
    前按 `r0.get("nhwc")` 分流（line 1869–1887），NCHW 分支无法拿到 `nhwc=True` 的 ready；
    属不可达防御性建议，本轮未加死分支。HardSigmoid 先转 f16 再 clamp 与先 clamp 再转在最终
    范围内等价（除 signed zero），实测误差 0.0。

## 4. 主机回归

最终版本日志 `/tmp/round42_act_regress.log`，`OVERALL_RC=0`：

| 套件 | 结果 |
|---|---:|
| `tools/test_xmnpu_ir.py` | 35/35（约 6 s） |
| `tools/test_xmnpu_lowering.py` | **253/253** |
| `tools/test_xmnpu_passes.py` | 29/29（约 27 s） |
| `tools/test_xmnpu_compile.py` | 32/32 |
| `tools/test_xmnpu_guard.py` | 209/209（8.281 s） |
| `tools/test_xmnpu_preflight.py` | 65/65（2.934 s） |
| `tools/test_xmnpu_robustness.py --no-write` | 40/40 |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26（37.4 s） |

`models/reports/p4_robustness.json` 未写脏；git 工作区仅本轮两工具/测试与文档改动。

## 5. 限制与未做

- 仅主机/离线 lowering 与 interpret 验证，**未真机**，没有新增/修改内核或 ELF。
- 仅支持 rank-4（NCHW/NHWC）、rank-3 NLC、rank-2 NC；rank-1/rank-5 与空张量结构化拒绝。
- 为实现 f32 语义，HardSigmoid 使用 2 个全长 f32 常量向量、HardSwish 使用 3 个全长 f32 常量
  向量 + 1 个零缓冲；大特征图会增加 plan 常量体积与内存，本轮不做 TileIR 标量广播优化。
- 不支持 per-channel（tensor-form）alpha/beta；仅 importer 接受的标量属性。P1 内部计算恒 f16 输出。
- 未使用 iceman；free-beam 只读复核未修改仓库。

## 6. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_ir.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_passes.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_compile.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_guard.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_robustness.py --no-write
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

## 7. 文档与 SDK

- toolchain 追加 §97；acceptance 更新（当前口径/证据范围）；根 README 增补 Round 43 条目。
- SDK 同步 2 工具 + 4 篇 notes（新增本笔记与同步记录），并更新 SDK 说明文档；详见
  `notes/xmnpu-p1-sdk-sync-20261225-act-ext.md`。
