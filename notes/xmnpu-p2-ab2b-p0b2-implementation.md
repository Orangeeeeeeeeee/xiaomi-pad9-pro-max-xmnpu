# P2-AB2b-P0B2 实现笔记（plan-only，C box2 / dispatch=2）

## 基线
- 复用 W4b-lite/P0-D-safe ELF（K=2、acc=1.0、输入 `ed132985…`、H1 `a3521e7e…`）；仅 plan C TMA box `512,1,1 -> 512,2,1`（C box rows 1->2），dispatch=2 不变。
- ELF SHA256 `9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40`（不变）。
- plan SHA256 `fc939bffefeea17c94bd9cab8eafe0d169cfe3010e2ed6eeb6c35edadfec553d`（B box8 修正后最终版）。
- meta SHA256 `f79096e7c169939276bc897ed664db85616a4c5b3cfff79b7bb603e1002ecb4e`。
- input SHA256 `ed132985…`（32768B），expected/H1 SHA256 `a3521e7e…`（4096B）。
- marker `P2-AB2b-P0B2`；合同名 `tma_probe_ab2b_p0b2_f32` / `tma_probe_ab2b_p0b2_f32_plan`。
- waiver=12（2x d4c/06 + 10x d60），`--no-waiver` FAIL 12。

## 合同分类（fail-closed）
- `no_extra_write`：rows0..1 == H1 exact 且 rows2..7 全 `0x55`；`ok=true`（仅探针级），但 `cbox2_proven=false`（不能证明 C box2 生效）。
- `box2_spill`：rows0..1 == H1 exact 且 rows2..7 任一 != `0x55`；`ok=false`；记录 spill 行/字节/NaN/Inf。
- `rows01_mismatch`：rows0..1 != H1 或缺失；`ok=false`。
- 优先 fail-closed：rc≠0/timeout/输出长度≠16384/健康异常/rows0..1 含 NaN/Inf → `ok=false` + FROZEN。
- `ok=True` 仅 `no_extra_write`；`cbox2_proven=false` / `production_ready=false` 恒成立（no_extra_write 不得当作 C box2 已证）。

## 几何安全证明
- B：box8（TMA P3=512,8,1,1），窗 `[0x8000,0xC000)`；B 最大读 row2 末 `0x9800 <= 0xC000`，不越 B 分配。
- C：box2（TMA P3=512,2,1,1），声明窗 `[0x4000,0x4800)`，分配 `[0x4000,0x8000)`；最坏写末 `0x6000`（rows0..3），`<=0x8000`（C 分配界），不碰 B / A `[0x0,0x800)`。
- 声明 C 窗被 box2 超出（超限 0x1800），风险已记录；C 最坏写末仍在 C 分配内。
- dispatch=2 + K=2；`buf c 16384 out` sentinel；预期最坏写 C rows0..2（≤0x5800），单窗、attempts=1、FROZEN、不重试。

## H1 oracle 来源
- 复用 W4b-lite/P0-D-safe H1 `a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba`（4096B，rows0..1），逐字节比对；不重新发明。

## Guard
- strict PASS waived=12；`--no-waiver` FAIL 12；新增 `PLAN_AB2B_P0B2_*` non-waivable 码。
- C 最坏写末 `<=0x8000` 断言；声明 C 窗超界风险标注。

## 测试
- 独立测试 `tools/test_xmnpu_p2_tma_probe_p0b2.py`（离线）。
- 本地 QA `artifacts/xmnpu/qa/run_local_tests.py`：30/30 PASS（集成时复跑）。

## Q113 复核同步（R140）
- Q113（`notes/xmnpu-p2-ab2b-p0b2-final-review.md`，commit 780dfc6）结论：**PASS（条件）**，可进 R139/单窗设备探针；代码/合同/guard/测试均正确，无硬阻塞。
- 设备窗前提（必须）：设备窗前重新 emit 产物；旧 artifacts（c5bf499b/b9a7e660）不可用，run_once preflight fail-closed 会拒绝 `--run`。本笔记已同步最终 SHA（plan fc939bff / meta f79096e7 / ELF 9bda4e7d / input ed132985 / expected a3521e7e）。
- Q113 软项（留作设备后清理，**本次不改代码/plan/guard/常量**，避免改变 plan SHA/影响设备窗）：(1) plan 注释行及 probe/run/guard docstring 残留旧 "B box2/[0x8000,0x9000)" 文案；(2) `box2_spill` 分类路径未单测；(3) `all_match` 诊断字段在 rows0..1 全 sentinel 时可能 True 但未被 run_once 消费；(4) Q113 报告中曾引旧产物尺寸（xkg 1045/meta 27910）与现行 1024/26776 口径需核对（现行代码/emit 为 1024/26776，与本 SHA 一致）。

## 未解项
- 真机单窗验证 C box2 是否改变 rows2..7（需 ds 探针）。
- row2 是否全零/NaN/有限需真机数据。
