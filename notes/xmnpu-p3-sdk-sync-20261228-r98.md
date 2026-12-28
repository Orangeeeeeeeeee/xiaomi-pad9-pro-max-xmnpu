# Round 98：P1 rank-3 NCL Pool1d dilation/ceil_mode 主机 lowering 集成与 SDK 同步记录（2026-12-28，flash/integrate-r98）

> 日期：2026-12-28 · 分支/worktree：`flash/integrate-r98`（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r98`） · 基线 main `69212df`（Round 97 校准提交 = Round 97 集成 `aa35ba6` + 同步记录计数校准） · TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r98` · **仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不得写 device proven。

## 1. 背景与集成

- 源分支：`qwen/pool1d-ext`，只 cherry-pick `75814b7`（父 `6c571b5`；4 files +693/-32）；本 worktree 提交 `b136f42`，无冲突自动应用；**未带源分支基线历史**；保留 main 的 R94–R97、ULP Path C、AB2b 备注。
- 集成范围：rank-3 NCL（`[N,C,L]`，f16）1D `MaxPool`/`AveragePool` 主机 lowering 扩展 `dilation>1`（仅 MaxPool）与 `ceil_mode=1`（N≥1），仅经既有 gather+tile fallback；rank-4 2D pool 路径不变（fail-closed 且逐字节回归）。
- 复核：diff vs `69212df` 恰为 4 files +693/-32；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/内核库/ELF/guard/preflight 未改；IR registry 87、`LOWERING_OPS` 49 不变。

## 2. 本轮改动

- `tools/xmnpu_lowering.py`（+65/-19）：
  - `_pool_common_1d` 移除 dilation/ceil 拒绝门禁，按 ONNX 规则推断 OW（ceil 边界 `if (OL-1)*S >= L+pl: OL-=1`；`num<0`/`OL<1` → `E_SHAPE_INFER`）。
  - `_lower_pool` rank-3 读取 dil/ceil；rank-4 恒 dil=1/ceil=0（2D 逐字节不变）；kc-asm `xmnpu_kernels_pool` 路径仅 `dil==1 and ceil_mode==0` 使用，否则回退 gather+tile fallback；AveragePool `avg_scale_pos` 改为 dilation/ceil 感知（零有效窗口仍拒绝）。
  - `_pool_fallback` 新增 dil 参数 + tail padding（`max_tap_w=(OW-1)*SW+(KW-1)*dil`、`tail=max(0,max_tap_w-(W+pl+pr-1))`）+ `kw*dil` 索引；dil=1/ceil=0 时 tail=0 逐字节不变。
- `tools/test_xmnpu_onnx_pool1d.py`（+36/-13）：旧负例 `dilation=2`/`ceil_mode=1` 因新支持改为正例（`pos dilation=2 numeric`、`pos ceil_mode=1 numeric`），参考实现 `_ref_maxpool1d` 扩展 `dil`/`ceil`（默认行为不变）；计数 144→148。
- `tools/test_xmnpu_onnx_pool1d_ext.py`（499 行新建）：139 项正/负例，对拍 ONNX ReferenceEvaluator + 独立 numpy（`atol=rtol=2e-2`），最大误差 0.000890；负例含 rank-4 dilation=2/ceil_mode=1、AveragePool+dilations（checker 拒绝）、MaxPool `eff_k>L`；自包含临时 fixture。
- `notes/xmnpu-p1-ncl1d-pool-ext.md`（93 行新建；本集成追加「集成记录」节）：语义、支持矩阵、实现、限制、复现。
- 文档/SDK：`README.md`（Round 98 节 + notes 计数）、`notes/xmnpu-toolchain-status.md` §152、`notes/xmnpu-v1-acceptance.md` 顶部 Round98 注（更新更新时间与 §20–§152 指针，**不改验收口径**）、本记录、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；SDK 镜像 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_pool1d.py`、`tools/test_xmnpu_onnx_pool1d_ext.py`、`notes/xmnpu-p1-ncl1d-pool-ext.md`、`notes/xmnpu-p3-sdk-sync-20261228-r98.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`。

## 3. 复审要点

- **rank-4 2D pool 逐字节不变**：`_pool_common` 未改、`_lower_pool` rank-4 恒 dil=1/ceil=0；用探针比对 worktree（`b136f42`）与主仓（`69212df`）12 个 pool case 的 plan md5 与 notes：diff=[]（rank-4 MaxPool 3 例 kc-asm、AveragePool 3 例；rank-3 标准 MaxPool 3 例 kc-asm、AveragePool 3 例 fallback，全部逐项一致）；rank-4 `dilation=2`/`ceil_mode=1` 独立 2 例负向探针均拒绝。
- **AveragePool 无 `dilations` 属性**：ONNX checker 直接拒绝（`Unrecognized attribute: dilations for operator AveragePool`）；语义不适用（非本项目限制）；ext 测试 `neg AveragePool dilations` 确认 checker 拒绝。
- **kc-asm 门控**：gather+tile fallback 探针确认 MaxPool dil=2 / ceil=1 / dil+ceil、AveragePool ceil=1（cip 0/1）notes 均为 `lowered via gather+tile_max/add fallback`、plan 无 pool 节点（非 kc-asm、非静默误算）；仅 dil==1/ceil==0 走 `xmnpu_kernels_pool`。
- 其它 fail-closed：MaxPool `eff_k>L+pl+pr` → `E_SHAPE_INFER`；AveragePool 零有效窗口仍拒绝；输入非 f16/f32、rank!=3、非 lifted NCL 既有门禁不变。
- 验收口径不变：按 ULP Path C 块，验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL，Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标（重新校准，未改口径）。
- 无新 ELF/kernel/ABI/guard/阈值/默认行为/验收口径变更；无 fake PASS。

## 4. 证据与验收状态

- 验收状态沿用 R96/R95/R94 与 ULP Path C 结论：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单独列出；tinyyolov3 非目标；原 23 注册表 22 device_pass = 17+5。
- 本轮为 P1 主机/离线 lowering 扩展，未触设备；**不得写 device proven**；dilation/ceil 组合未真机验证。
- 测试证据（TMPDIR 日志）：pool1d_ext 139/139（max 0.000890）、pool1d 148/148、lowering 311/311、py_compile OK、QA 26/26（35.2s，FAILS []）。

## 5. 主机回归

- TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r98`；fixtures（`tools/fsr4/tests`、`models/reports`、`models/prepared`、`models/golden` 及根临时单数组 npz）仅临时只读 symlink，跑后删除；无漏入提交的 symlink/tmp/onnx/npz/__pycache__。
- 39 条目全部 RC=0：pool1d_ext 139、pool1d 148、lowering 311、conv1d 13、gap1d 111（max_abs 0.000464）、gmp1d 76、globalmaxpool 86、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、concat1d 32、pad1d 65、io_ncl1d 52、softmax 25、resize 36、ncl1d_act 23、bn1d 41、ops_kernels 8/8、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、p4_evidence 8/8、ulp_report 23/23、e2e_registry 5/5、e2e_model 29/29、pool_local 13、slice1d 38、split1d 33、layout_ops 30/30、bcast 16、robustness 40/40、compile 32/32、ncl1d_bcast 35、ncl1d_bcast_pos 40。
- 异常复核：`test_xmnpu_ulp_report.py` 首跑因 worktree `artifacts` 为 symlink、`os.walk` 不跟随而命中 `models/golden/attn_pool.npz` 多数组 → `npz_ambiguous_key`；在 worktree 根置临时单数组 npz 后 23/23 PASS（临时文件已删），属环境夹具问题非代码回归。robustness 测试经 symlink 写回 `models/reports/p4_robustness.json`，已 `git checkout --` 恢复。
- 环境：`tools/mlvenv/bin/python`；`test_xmnpu_lowering.py` 的 mnist golden 段经临时只读 symlink 就绪后 311/311 PASS；fixtures 文字与 R97 相同：无 numpy 系统 python3 不用于运行。

## 6. 计数（tracked 与主仓磁盘含 ignored artifacts 口径）

- 根 `tools/*.py`：304（基线 main `69212df` 303 + 新增 `test_xmnpu_onnx_pool1d_ext.py` 1）。
- 根 `notes/*.md`：394 篇（基线 392 + `xmnpu-p1-ncl1d-pool-ext.md` + 本记录）；`notes/` 共 397 文件（基线 395 + 2）。
- 本轮 worktree `git ls-files sdk/xmnpu`：843 files（基线 main 840 + 新增 3：`tools/test_xmnpu_onnx_pool1d_ext.py`、`notes/xmnpu-p1-ncl1d-pool-ext.md`、`notes/xmnpu-p3-sdk-sync-20261228-r98.md`）；worktree `find sdk/xmnpu -type f` 843（tracked==磁盘，无 ignored 残留）；`du -sb sdk/xmnpu` = 21,163,476 B。
- 基线 main `69212df`：`git ls-files sdk/xmnpu` 840 files / 21,103,435 B；根 tools 303 py、notes 392 md / 395 files。
- 主仓 main ff 后实测（`/vol1/1000/DeepSeek 工作区/小米Pad项目`）：`git ls-files sdk/xmnpu` 843 files；主仓磁盘 `find sdk/xmnpu -type f` 1575 files（tracked 843 + ignored/untracked 732）；`du -sb sdk/xmnpu` = 299,601,536 B（含 ignored 产物/工具链，与 R97 同口径）；根 tools 304 py、notes 394 md / 397 files。
- 记录=实测：本节在 main ff 后实测校准并随独立校准 commit 提交，随后再次 ff main；提交链 `69212df → b136f42`（cherry-pick）`→ 2fff8d9`（文档/SDK 同步）`→ 校准提交`（本节计数，HEAD）。

## 7. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。
- dilation/ceil 为 P1 主机支持，未真机验证；rank-4 2D pool `dilation!=1`/`ceil_mode!=0` 仍 fail-closed（逐字节不变）；AveragePool+dilations 由 ONNX checker 拒绝；MaxPool `eff_k>L+pl+pr` fail-closed。
- 预存在 RuntimeWarning 注（/vol1 numpy/pynvml 环境）与 R97 一致，非本轮改动。
- 主仓仅 `git merge --ff-only`（不 push）；ff 后确认 worktree 与 main 均为 clean。
