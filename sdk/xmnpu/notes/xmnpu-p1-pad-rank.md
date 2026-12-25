# xmnpu P1 Pad：rank-3 NLC / rank-2 NC 零填充 lowering（Round 44，2026-12-25）

> 状态：**主机/离线完成并独立复核 PASS**；未触设备/ADB、无新 plan/ELF、未改 guard/preflight 规则或 waiver、未真机。
> 触发：用户要求继续用子代理（m22644）；lead 将本轮独立实现派给免费子代理 **free-beam**（隔离 worktree，分支 `free-beam/pad-rank`，基于 `129014d`），实现提交 `57fd174`，lead 复核后快进合入 main。
> 独立只读复核：新子代理 **beam-pad-review**（provider `dsh-opencode-go` / model `beam-contributor`，只写 `/tmp/free_eval/beam_pad_review/`）**PASS**；未使用 iceman。

## 1. 实现

- 文件：`tools/xmnpu_lowering.py` 的 `_lower_pad`（line 2944）；`LOWERING_OPS["Pad"]` 策略字符串同步。
- rank-4 行为保持不变（`[N,C,H,W]`，既有 zero/reflect/edge 限制）。
- 新增 rank-3 `[N,L,C]`：pads 长度 6，顺序 `[N0,L0,C0,N1,L1,C1]`；支持 constant zero 的 N/L 与 channel pad。channel pad 输出物理通道 `Cp_out=_align(C_out)`，行间以 `dst_row=Cp_out` 放置，源数据以 `pc0`/`Cp` 写入；无 channel pad 时直接复用 `Cp_out==Cp`。
- 新增 rank-2 `[N,C]`：pads 长度 4，顺序 `[N0,C0,N1,C1]`；支持 constant zero 的 N 与 channel pad（多行 `copy2d`，行步长 `Cp/Cp_out`）。
- 输出 ready 元数据包含 rank 对应字段（rank3: N/L/C/Cp/logical_shape；rank2: N/C/Cp/logical_shape）与 `nhwc` 拒绝；`io_layout` 输出 `channel_pad` 与实际 Cp 一致。
- 拒绝路径：负 pad、空维、`pads` 长度/形状不匹配、`mode=reflect/edge`、非零 constant、rank-1/rank-5 与 NHWC 布局，均结构化 `E_LOWERING`/import 期诊断。
- 节点上限：rank-3 channel pad 沿用 `N<=4096` copy2d 节点上限（超限 `E_LOWERING`）；rank-2 无同类固定上限；rank-3/2 无 channel pad 路径未另设 N 上限（与既有 rank-4 无 channel pad 行为一致，需在大型图上注意 plan 体积）。
- 仅 lowering 层；不涉及 importer/IR/passes/`xmnpu_ops`/内核/runner。

## 2. 测试

- `tools/test_xmnpu_lowering.py`（line 1685 起）新增 14 个检查（253→**267**）：
  - `pad_r3_zero_nl_accuracy/shape`：`[2,3,4]`，pads `[1,2,0,1,2,0]` → `[4,7,4]`，对照 `np.pad`；
  - `pad_r3_zero_channel_accuracy/shape`：`[2,3,4]`，pads `[0,0,0,0,1,2]` → `[2,3,7]`，并检查 `io_layout.channel_pad=16` 等元数据；
  - `pad_r2_zero_nc_accuracy/shape`：`[3,4]`，pads `[1,1,1,2]` → `[5,7]`，对照 `np.pad`；
  - rank-3/2 reflect（含零 pad）、负 pad、shape 不匹配、空维诊断；rank-3 channel N=4096 上限边界可展开、N=4097 结构化拒绝及诊断；rank-4 新增对照保持通过。
- 命令：`PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py` → **`SUMMARY 267 passed, 0 failed`**。

## 3. 全量主机回归

日志 `/tmp/round44_regress.log`，`OVERALL_RC=0`（2026-12-25 07:50–07:52，仅主机/离线）：

| 套件 | 结果 |
| --- | --- |
| `tools/test_xmnpu_ir.py` | 35/35 passed（6.02s） |
| `tools/test_xmnpu_lowering.py` | 267/267 passed（0 failed） |
| `tools/test_xmnpu_passes.py` | 29/29 passed（25.13s） |
| `tools/test_xmnpu_compile.py` | 32/32 passed（0 failed，6s） |
| `tools/test_xmnpu_guard.py` | ran=209 failures=0 errors=0 skipped=0（PASS） |
| `tools/test_xmnpu_preflight.py` | 65/65（2.956s，OK） |
| `tools/test_xmnpu_robustness.py --no-write` | 40/40 PASS |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS（total 34.6s） |

未触设备/ADB；未生成新 ELF/plan；未修改 guard/preflight 规则或 waiver。

## 4. 复核

- **实现复核（free-beam 自测）**：提交 `57fd174`，修改仅 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`（+298/−78）；worktree 干净；只改 lowering/测试。
- **独立复核（beam-pad-review，只读）结论 PASS**：
  - 报告 `/tmp/free_eval/beam_pad_review/review.md`，探针 `/tmp/free_eval/beam_pad_review/probe_pad.py`；
  - 官方 `tools/test_xmnpu_lowering.py` 267/267 PASS；独立探针 **39/39 PASS**（rank3 N/L 全零 pad、rank3 channel+N/L、rank2 有无 channel pad、Cp 对齐过渡、N=4096 上限、错误路径、NumPy `np.pad` 对照、ready/io_layout 元数据）；
  - 未发现阻断性 correctness 问题；残余风险：reflect/edge/非零 constant 仍不支持（P1 口径），多算子链与大 L 未专项压测。
- 审查中观察到的非阻断语义细节：
  - rank-3/2 的 reflect 即使 pads 全 0 也会拒绝，而 rank-4 零 pad reflect 会按复制处理；本轮按 rank-3/2 不支持 reflect 统一拒绝，不改变 rank-4；
  - rank-3 channel pad 有 N≤4096 节点上限，rank-2 与无 channel pad 分支无同一固定上限；
  - 上述限制不阻塞本轮主机 lowering 验收。

## 5. 限制

- 仅主机/离线；未做真机、未生成新 plan/ELF、无性能数据。
- 支持范围：rank-4（既有）+ rank-3 NLC（pads 6）+ rank-2 NC（pads 4），constant zero；channel pad 仅用于逻辑输出 C=7/C 等对齐场景。
- 不支持：rank-1/rank-5、NHWC 布局、`reflect/edge`（rank3/2 及 rank4 沿既有口径）、非零 constant、负 pad；reflect/edge 的非零 pad、非 16 对齐 C 的性能/大图计划体积未做专项压测。
- 复核/实现代理：free-beam 实现、beam-pad-review 独立只读复核；未使用 iceman。

## 6. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python -m py_compile \
  tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
git show --stat 57fd174
```

全量主机回归日志：`/tmp/round44_regress.log`（仓库外临时日志）。

## 7. 同步与提交

- 主工作区合并：`git merge --ff-only free-beam/pad-rank`，main `129014d` → `57fd174`；随后本轮文档/同步改动另行提交（见 Git 历史）。
- 文档：本笔记 + `notes/xmnpu-toolchain-status.md` §98 + `notes/xmnpu-v1-acceptance.md` + README；SDK 同步记录见 `notes/xmnpu-p1-sdk-sync-20261225-pad-rank.md`。
