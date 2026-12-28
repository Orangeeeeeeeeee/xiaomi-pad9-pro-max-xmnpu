# Round 96 P1 rank-3 NCL 逐点常量位置/批次广播主机 lowering 集成与 SDK 同步记录（2026-12-28，flash/integrate-r96）

> 日期：2026-12-28（Asia/Shanghai）· 分支/worktree：`flash/integrate-r96` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r96` · 基线 main `7d280de`（Round 95 同步 + P2 TMA-in-loop/loop8 决策 note）· TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r96` · **仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不得写 device proven。

## 1. 背景与集成

- 仅 cherry-pick `qwen/bcast-pos@a6f6fbe` 单提交（父 `52b9ddb`；4 files +671/-41：`tools/xmnpu_lowering.py` +101/-27、`tools/test_xmnpu_onnx_ncl1d_bcast.py` +10/-14、`tools/test_xmnpu_onnx_ncl1d_bcast_pos.py` 427 行新建、`notes/xmnpu-p1-ncl1d-bcast-pos.md` 133 行新建）到 `flash/integrate-r96`，无冲突自动合并，提交 `effca50`；diff vs `7d280de` 为 **4 files +671/-41**（保留 R95 Slice/Split、R95 校准、P2 TMA-in-loop/loop8 决策 note 与 R94/R93/R91/R89–R90 全部既有行为）。
- 说明：上游 `notes/xmnpu-p1-ncl1d-bcast-pos.md` §3 曾写 `tools/xmnpu_lowering.py` +111/−41；实测本提交对该文件为 **+101/−27**（整体仍 4 files +671/−41），本轮同步已修正该行，不改代码语义。
- 保留 R95/R94 等全部内容；IR registry **87 不变**、`LOWERING_OPS` **49 不变**；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/模型注册表结论未改。
- 仅主机 lowering/`interpret` 对拍；**无新 ELF/kernel/runtime/plan ABI**；不改 guard/preflight/阈值/默认行为/融合框架/QA；未用 stride-0 TMA。

## 2. 本轮改动

- `tools/xmnpu_lowering.py`（+101/-27，Stage C 位置/批次广播仅常量操作数）：
  - 新增 `_materialize_rows_block(block16, times, mode, tag)`：`mode='tile'` 行块整体重复（`np.tile(b,(times,1))`），`mode='repeat'` 每行连续重复（`np.repeat(b,times,axis=0)`）；缓存键 `("rowsblk_full", 行块字节hex, times, mode)`，全零行块用 `_zero_buf`，`size==0` 或 `times<1` → `E_LOWERING`。
  - 扩展 `_ncl1d_const_bias_buf(node, operand, arr, out_shape, N, C, L, Cp)`：Stage B 通道偏置（`[C,1]`/`[1,C,1]`，`ch==C`）逐字节不变；新增 `[C,L]`、`[1,C,L]`、`[1,1,L]`（`L>1`）行块 tile N 次，及 `[N,C,1]`（`N>1`）行块每行 repeat L 次；常量可在任一操作数位置，覆盖 `Add`/`Sub`/`Mul`，`Sub` 保持 ONNX 顺序；物化为完整 NHWC f16 缓冲 `[N,1,L,Cp]`（`N*L` 行 × `Cp`，值 + `(Cp-C)` 零填充）。
  - `_lower_elementwise` const 分支调用点更新为 Stage B/C；标量、同 shape 双 ncl1d、通道偏置、NLC/rank-4/rank-2 路径逐字节不变；输出仍为 rank-4 lifted ncl1d ready。
- `tools/test_xmnpu_onnx_ncl1d_bcast_pos.py`（新增，427 行，**40/40 PASS**）：正例 27（Add/Sub/Mul × `[C,L]`/`[1,C,L]`/`[1,1,L]`/`[N,C,1]` × N=1/2 × C=5/8/16/17 × L 奇偶；常量在前；Conv1d→Add→Relu/BN1d/Pad/Concat 链；GAP1d→Add[N,C,1] 回归；标量/`[C,1]`/`[1,C,1]`/双 ncl1d 回归）+ 负例 13（`[1,L]`、rank-1 `[C]`、`[N,1,1]`、`[C,L,1]`、`[C,L+1]`、`[C+1,L]`、rank-4 `[1,C,L,1]`、动态 `[N,C,1]`/`[C,L]`/`[1,1,L]`、f64 bias、rank-5、NLC/NCL 混用）；**40 passed, 0 failed**，正例最大误差 **0.011019**（ATOL=2e-2）。
- `tools/test_xmnpu_onnx_ncl1d_bcast.py`（Stage B，+10/-14，**35/35 PASS**）：移除 4 个现已支持的形状 fail-closed 断言（改指向新测试文件），新增 `[N,1,1]` 负例；**35 passed, 0 failed**，正例最大误差 0.013078。
- `notes/xmnpu-p1-ncl1d-bcast-pos.md`（新增，133 行；同步修正 §3 diffstat 为 +101/−27）。
- `notes/xmnpu-toolchain-status.md`：新增 §150。
- `notes/xmnpu-v1-acceptance.md`：新增 Round 96 顶部注、更新时间行。
- `README.md`：新增 Round 96 节、更新 `notes/` 计数与 Round 96 指向。
- `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`：新增 Round 96 节。
- SDK 镜像：新增 `tools/test_xmnpu_onnx_ncl1d_bcast_pos.py`、`notes/xmnpu-p1-ncl1d-bcast-pos.md`、`notes/xmnpu-p3-sdk-sync-20261228-r96.md`；更新 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_bcast.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；`diff -q` 校验字节一致。

## 3. 证据与验收状态（当前口径，保留 R95/R94）

- Gate M1 **PASS**；验收 1 **PASS**；验收 2/3/4 **PARTIAL**；Gate M4 项1 **PASS**、项2/3/4 **PARTIAL**。
- 真实模型真机通过 = **17 = 15 f16 + 2 int8**；P4 **5 个合成非 CNN 单列**（不计入 17）；`tinyyolov3` = v1 非目标 local fail；23 模型注册表 device_pass 条目 22 = 17 + 5。**本轮不改任何验收口径/阈值/guard/模型注册表结论**。
- 新增能力（主机/离线）：rank-3 NCL `[N,C,L]` f16 逐点 `Add`/`Sub`/`Mul` **常量操作数位置/批次广播（Stage C）**：
  - 支持形状：`[C,L]`、`[1,C,L]`（沿 N 广播）；`[1,1,L]`（沿 N/C 广播）；`[N,C,1]`（N>1，沿 L 广播）；常量可在任一操作数位置，`Sub` 保持 ONNX 顺序；标量/`[C,1]`/`[1,C,1]`/双 ncl1d 同 shape 既有路径不变。
  - 物理实现：常量物化为完整 NHWC f16 缓冲 `[N,1,L,Cp]`（行主序 `N*L` 行 × `Cp`，`[C,Cp)` 置零），行块 tile/repeat 后经全 hex 缓存复用；未新增 kernel/ELF/runtime/plan ABI，未用 stride-0 TMA。
  - **fail-closed**：非上述形状的非常量广播（`[1,L]`、rank-1 `[C]`、`[N,1,1]`、`[C,L,1]`、rank-4/5、`[C,L']`/`[C',L]`、动态 `[N,C,1]`/`[C,L]`/`[1,1,L]`、f64 bias）分别以 `E_LOWERING`/`E_SHAPE_INFER`/`E_DTYPE` 拒绝；NLC/NCL 混用 `E_LOWERING`；**动态位置/批次广播未实现**；**仅主机 `interpret` 对拍，未真机验证**（不得写 device proven）。

## 4. 主机回归（TMPDIR=`.tmp_flash_r96/`，fixtures 仅临时只读 symlink 后全部删除；34 条目全部 RC=0）

- py_compile（`tools/xmnpu_lowering.py` + 相关测试）：PASS
- bcast_pos（`test_xmnpu_onnx_ncl1d_bcast_pos.py`）：**40/40 PASS**（最大误差 0.011019，ATOL=2e-2）
- bcast（`test_xmnpu_onnx_ncl1d_bcast.py`）：**35/35 PASS**（最大误差 0.013078）
- lowering：**311/311 PASS**；IR：**36/36 PASS**；passes：**35/35 PASS**
- ncl1d_act：**23/23 PASS**；bn1d：**41/41 PASS**；conv1d：13/13；conv1d_batch：19/19；conv_batch：15/15
- convtranspose：33/33（`test_xmnpu_convtranspose.py`）；convtranspose_batch：24/24（另 convtranspose1d 30/30、convtranspose1d_batch 35/35）
- concat1d：32/32；pad1d：65/65；pool1d：144/144；gap1d：111/111（max_abs 0.000464）；gmp1d：76/76；globalmaxpool：86/86；io_ncl1d：52/52；slice1d：38/38；split1d：33/33；slice：8/8
- guard：**209/209 PASS**；preflight：**65/65 PASS**；runner_preflight：**14/14 PASS**；frame_manifest：**13/13 PASS**
- p4_evidence：8/8；e2e_registry：5/5；e2e_model：29/29
- ulp_report：**23/23 PASS**（1 条件 SKIP：仓库无 .npy/.npz）
- QA（`artifacts/xmnpu/qa/run_local_tests.py`）：**26/26 PASS**（35.7s，FAILS []）
- 环境说明：按任务指示用主仓只读逐文件 symlink 临时补齐 `models/prepared` 23 个 onnx、`models/golden` 27 个 npz、`tools/fsr4/tests` 4 个 npz；**ulp_report 在无 npz 链接状态下运行**以覆盖「无 npz」条件（`test_real_repo_smoke` 条件 SKIP；若带多 key fsr4 npz 夹具，其既有 smoke 假设单数组会报 `npz_ambiguous_key`，属夹具假设而非本轮代码回归）；跑完已删除全部 symlink 与空目录，worktree 无残留夹具，`__pycache__` 已清理。

## 5. 计数（worktree 实测；main ff 后实测）

- root（基线 7d280de → 本轮）：tools **300 → 301** py（+1 新测试）；notes **388 md / 391 files → 390 md / 393 files**（+p1 note + 本记录；基线已含 R95 后的 P2 TMA-in-loop/loop8 决策 note）。
- sdk/xmnpu（worktree 实测，本记录与镜像计入）：`git ls-files sdk/xmnpu` **836** files / **20,967,818** B；`find sdk/xmnpu -type f` **836** files / **20,967,818** B（worktree 内无未跟踪产物，find==tracked）；`du -sb sdk/xmnpu` **21,008,686** B（含目录元数据）。
- 基线（main `7d280de`，主仓实测）：sdk/xmnpu tracked **833** files / **20,910,481** B；主仓磁盘 `find sdk/xmnpu -type f` **1565** files / **299,323,844** B、`du -sb sdk/xmnpu` **299,389,646** B——额外 **732** files / **278,413,363** B 为 main 既有 ignored 未跟踪产物（`sdk/xmnpu/artifacts/`、`sdk/xmnpu/tools/npu/out/`），不进入提交、不计入 tracked 口径。
- SDK 增量：tracked **+3**（`tools/test_xmnpu_onnx_ncl1d_bcast_pos.py`、`notes/xmnpu-p1-ncl1d-bcast-pos.md`、`notes/xmnpu-p3-sdk-sync-20261228-r96.md`）；镜像更新 6 文件（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_bcast.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`）。
- 同步范围：root `README.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p1-ncl1d-bcast-pos.md`、`notes/xmnpu-p3-sdk-sync-20261228-r96.md`、2 个 tools 文件；SDK `README.md`、`CHANGELOG.md` 与上述 notes/tools 镜像；`diff -q` 校验镜像字节一致。
- **main ff 后口径（main `0f5808e` 及本校准提交，主仓实测）**：root tools **301** py；notes **390** md / **393** files；sdk/xmnpu tracked **836** files / **20,967,818** B（与 worktree 实测一致）；主仓磁盘 `find sdk/xmnpu -type f` **1,568** files / **299,381,181** B、`du -sb sdk/xmnpu` **299,447,171** B——额外 **732** files / **278,413,363** B 为 main 既有 ignored 未跟踪产物（`sdk/xmnpu/artifacts/`、`sdk/xmnpu/tools/npu/out/`），不进入提交、不计入 tracked 口径；worktree 内 find==tracked。
- **校准说明**：本记录写入并镜像后，sdk/xmnpu tracked bytes 与 `du` 以 `git ls-files`/`find`/`du -sb` 实测终值为准（本记录自身字节已计入）；main ff 后按主仓实测校准并补充上文口径（校准提交仅更新本记录及镜像，不改代码）。

## 6. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。
- **仅常量操作数**支持位置/批次广播；动态 `[N,C,1]`/`[C,L]`/`[1,1,L]` 显式 fail-closed；`[1,L]`、rank-1 `[C]`、`[N,1,1]`、rank-4/5 等不在支持范围 fail-closed；f64/NLC-NCL 混用拒绝。
- 物化为完整 hex 常量缓冲（`N*L*Cp` f16），超大 `N*L` 缓冲线性增长（P1 已知取舍，无 stride-0 TMA）。
- 无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/阈值/默认行为/融合框架/QA/验收口径/模型注册表结论；`xmnpu_ir.py`/importer/registry 未改。
- 仅主机 `interpret` 对拍，**未真机验证**；真机冒烟由 lead 另行安排。
- 主仓 ff 仅 ff（不 push）；最终 commit 以本记录校准后的 main 实测计数为准。
