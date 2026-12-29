# P2-AB2b-P0B2 实现笔记（plan-only，C box2 / dispatch=2）

## 基线
- 复用 W4b-lite/P0-D-safe ELF（K=2、acc=1.0、输入 `ed132985…`、H1 `a3521e7e…`）；仅 plan C TMA box `512,1,1 -> 512,2,1`（C box rows 1->2），dispatch=2 不变。
- ELF SHA256 `9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40`（不变）。
- 新 plan SHA256 `c5bf499b4ba2d5d0d1fc4404166de1f848050c0cd4a54b832c415fa71d70f0f6`（B box8 修正后重新生成）。
- marker `P2-AB2b-P0B2`；合同名 `tma_probe_ab2b_p0b2_f32` / `tma_probe_ab2b_p0b2_f32_plan`。
- waiver=12（2x d4c/06 + 10x d60），`--no-waiver` FAIL 12。

## 合同分类（fail-closed）
- `no_extra_write`：rows0..1 == H1 exact 且 rows2..7 全 `0x55`；`ok=true`，但 `cbox2_proven=false`（不能证明 C box2 生效）。
- `box2_spill`：rows0..1 == H1 exact 且 rows2..7 任一 != `0x55`；`ok=false`；记录 spill 行/字节/NaN/Inf。
- `rows01_mismatch`：rows0..1 != H1 或缺失；`ok=false`。
- 优先 fail-closed：rc≠0/timeout/输出长度≠16384/健康异常/rows0..1 含 NaN/Inf → `ok=false` + FROZEN。

## 几何安全证明
- C 分配 16KiB `[0x4000,0x8000)`；C 声明窗 `[0x4000,0x4800)`（box2 最坏写至 0x5000/0x5800，超出声明窗，风险已记录）。
- C 最坏写末 `<=0x8000`（C 分配界），不碰 B `[0x8000,0x9000)` / A `[0x0,0x800)`。
- dispatch=2 + box2 预期最坏写 C rows0..2（≤0x5800），单窗、attempts=1、FROZEN、不重试。

## H1 oracle 来源
- 复用 W4b-lite/P0-D-safe H1 `a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba`（4096B，rows0..1），逐字节比对；不重新发明。

## Guard
- strict PASS waived=12；`--no-waiver` FAIL 12；新增 `PLAN_AB2B_P0B2_*` non-waivable 码。
- C 最坏写末 `<=0x8000` 断言；声明 C 窗超界风险标注。

## 测试
- 独立测试 `tools/test_xmnpu_p2_tma_probe_p0b2.py`（离线）。
- 本地 QA `artifacts/xmnpu/qa/run_local_tests.py`：30/30 PASS。

## 已知风险
- 声明 C 窗 `[0x4000,0x4800)` 被 box2 超出；C 最坏写末 `0x6000`（rows0..3），C 分配界 `0x8000`，声明窗超限 `0x1800`；需真机验证 tile 行映射；`no_extra_write` 不能证明 C box2 生效，`box2_spill` 仅证多写不证正确，均非生产 PASS。
- B 使用 P0-D-safe B box8（窗 [0x8000,0xC000)、TMA P3=512,8,1,1），与 W4b-lite B box2（窗 [0x8000,0x9000)）不同；B max consumed row2 读末 0x9800 < 0xC000，不越 B 分配。
- 设备未运行；单窗命令需持锁/超时，异常即停 FROZEN。

## 未解项
- 真机单窗验证 C box2 是否改变 rows2..7（需 ds 探针）。
- row2 是否全零/NaN/有限需真机数据。
```