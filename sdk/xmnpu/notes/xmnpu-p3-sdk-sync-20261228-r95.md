# Round 95 P1 rank-3 NCL Slice/Split 主机 lowering 集成与 SDK 同步记录（2026-12-28，ice/integrate-r95）

> 日期：2026-12-28（Asia/Shanghai）· 分支/worktree：`ice/integrate-r95` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r95` · 基线 main `52b9ddb`（Round 94 同步后）· TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_ice_r95` · **仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不得写 device proven。

## 1. 背景与集成

- 仅 cherry-pick `qwen/slice-split@613e59e` 单提交（父 `52b9ddb`；4 files +1086/-2：`tools/xmnpu_lowering.py` +166/-2、`tools/test_xmnpu_onnx_slice1d.py` 411 行新建、`tools/test_xmnpu_onnx_split1d.py` 376 行新建、`notes/xmnpu-p1-ncl1d-slice-split.md` 133 行新建）到 `ice/integrate-r95`，无冲突，提交 `ed78efb`；diff vs `52b9ddb` 为 **4 files +1086/-2**（无冲突，双方语义均保留：上游 Slice/Split ncl1d 分支 + R94/R93/R91/R89–R90 既有行为）。
- 保留 R94 全部内容（P4 证据矩阵/ULP 诊断只读工具、R93 Concat1d、R92 证据/验收计数口径、R89–R91 ncl1d 链）；IR registry **87 不变**、`LOWERING_OPS` **49 不变**；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/模型注册表结论未改。
- 仅主机 lowering/`interpret` 对拍；无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/阈值/默认行为/融合框架/QA。

## 2. 本轮改动

- `tools/xmnpu_lowering.py`（+166/-2）：`_lower_slice`/`_lower_split` 插入 `r.get("ncl1d") and rank == 3` 分支（在 rank4/rank3 布局分支前）；`_lower_slice` 将 `_ensure_ready` 提前到 axis 范围检查后，并把既有通道 step 检查加 `and not r.get("ncl1d")` 守卫（NCL axis==2 为 L 轴）；新增 `_ncl1d_geom(r, in_shape, label, op)`、`_lower_slice_ncl1d(...)`、`_lower_split_ncl1d(...)`；输出恒写 rank-4 lifted ncl1d ready（`logical_shape=(N_o,1,L_o,Cp_o)`、`ncl_logical_shape=(N_o,C_o,L_o)`、`Cp_o=_align(C_o)`）。
- `tools/test_xmnpu_onnx_slice1d.py`（新增，411 行 / 38 项）：axis N/C/L、负 axis/indices、N/L step、C 非对齐、L 奇偶、N=1/2、图输出 IO（`logical_layout=NCL`/`physical_layout=NHWC`/`logical_shape`）、链式 Conv1d→Slice→Relu/Slice→Concat/Slice→Pad/Slice→Conv1d；负例 C 轴 step>1、负 step、零尺寸输出、shape 不符、多轴。纯 Slice 拷贝最大误差 **0**；链式最大误差 **0.000460885**（ATOL_CHAIN=2e-2）。
- `tools/test_xmnpu_onnx_split1d.py`（新增，376 行 / 33 项）：axis N/C/L、负 axis、非均匀 split/等分、2/3 输出、C 非对齐逐段 `Cp` 对齐、多输出图 IO、Split→Relu/Split→Concat/Conv1d→Split→Relu；负例 split 段和≠轴维、零尺寸段、axis 越界。纯 Split 拷贝最大误差 **0**；链式最大误差 **0.000307381**（ATOL_CHAIN=2e-2）。
- `notes/xmnpu-p1-ncl1d-slice-split.md`（新增，133 行 + 本轮集成记录）。
- `notes/xmnpu-toolchain-status.md`：新增 §149。
- `notes/xmnpu-v1-acceptance.md`：新增 Round 95 顶部注、更新时间行。
- `README.md`：新增 Round 95 节、更新 `notes/` 计数。
- `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`：新增 Round 95 节。
- SDK 镜像：`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_slice1d.py`、`tools/test_xmnpu_onnx_split1d.py`、`notes/xmnpu-p1-ncl1d-slice-split.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p3-sdk-sync-20261228-r95.md`。

## 3. 证据与验收状态（当前口径，保留 R94/R93/R92）

- Gate M1 **PASS**；验收 1 **PASS**；验收 2/3/4 **PARTIAL**；Gate M4 项1 **PASS**、项2/3/4 **PARTIAL**。
- 真实模型真机通过 = **17 = 15 f16 + 2 int8**；P4 **5 个合成非 CNN 单列**（不计入 17）；`tinyyolov3` = v1 非目标 local fail；23 模型注册表 device_pass 条目 22 = 17 + 5。**本轮不改任何验收口径/阈值/guard/模型注册表结论**。
- 新增能力（主机/离线）：rank-3 NCL `[N,C,L]` f16 **Slice/Split 主机 lowering**，消费并产出 `ncl1d` lifted 表示（物理 NHWC `[N,1,L,Cp]`，逻辑 `[N,C,L]`）。
  - 语义：纯拷贝/重排。Slice axis N：step==1 整段 copy2d、step>1 逐 batch 拷贝；L：step==1 逐 batch 段拷贝、step>1 逐 (batch,位置) 拷贝；C：step==1 逐行拷贝 `copy=length`（`src_row=Cp`/`dst_row=Cp_o`）。Split axis N/C/L 逐段 copy2d，通道段 `Cp` 逐段对齐（`dst_row=_align(part)`），pad 区不覆盖相邻段。输出可作 Conv1d/Relu/Concat/Pad 输入及图输出。
  - fail-closed/限制：**C 轴 step>1 `E_LOWERING`**（hint 改写为通道轴 Gather/逐通道 Slice 链）；负 step 全局拒绝；多轴 Slice `E_LOWERING`；strided N/L 上限 `length≤4096` / `N*length≤4096`（copy2d 行循环 `rows≤65535`）；零尺寸输出/段 `E_SHAPE_INFER`；split 段和≠轴维 `E_SHAPE_INFER`；part<=0 拒；axis 越界 `E_ATTR_VALUE`；动态 shape/非 const starts/ends/axes/steps/split 不支持（importer 既有约束）；**仅主机 `interpret` 对拍，未真机验证**（不得写 device proven）。

## 4. 主机回归（TMPDIR=`.tmp_ice_r95/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0）

- py_compile（`tools/xmnpu_lowering.py` + 2 新测试）：PASS
- slice1d：38/38 PASS（最大误差 纯拷贝 0 / 链式 0.000460885）
- split1d：33/33 PASS（最大误差 纯拷贝 0 / 链式 0.000307381）
- slice：8/8 PASS
- lowering：311/311 PASS
- IR：36/36 PASS
- passes：35/35 PASS
- guard：209/209 PASS
- preflight：65/65 PASS
- conv1d：13/13 PASS
- conv1d_batch：19/19 PASS
- conv_batch：15/15 PASS
- convtranspose：33/33 PASS（`test_xmnpu_convtranspose.py`）
- convtranspose_batch：24/24 PASS（`test_xmnpu_onnx_convtranspose_batch.py`；另跑 `test_xmnpu_onnx_convtranspose1d.py` 30/30、`test_xmnpu_onnx_convtranspose1d_batch.py` 35/35）
- concat1d：32/32 PASS
- pad1d：65/65 PASS
- pool1d：144/144 PASS
- gap1d：111/111 PASS（max_abs 0.000464）
- gmp1d：76/76 PASS
- gmp（globalmaxpool）：86/86 PASS
- bn1d：41/41 PASS
- io_ncl1d：52/52 PASS
- p4_evidence：8/8 PASS
- ulp_report：23/23 PASS（1 条件 SKIP：无 .npy/.npz）
- e2e_registry：5/5 PASS
- e2e_model：29/29 PASS
- QA（`artifacts/xmnpu/qa/run_local_tests.py`）：26/26 PASS（35.4s，FAILS []）
- 环境说明：按任务指示用主仓临时只读 symlink 补齐 worktree 夹具（`models/prepared` 23 个 onnx、`models/golden/*.npz` 27 个、`tools/fsr4/tests/*.npz` 4 个，逐文件链接）；`ulp_report` 在无 npz 链接状态下运行以覆盖「无 npz」条件（真实仓库 smoke SKIP）；跑完已删除全部链接，工作树 clean；无环境失败。

## 5. 计数（worktree 实测；main ff 后由 lead 校准磁盘口径）

- root：tools **300** py（顶层；R94 基线 298 + 2 新测试）；notes **387** md / **390** files（R94 基线 385 md / 388 files + 新增 p1 note + 本记录）。
- sdk/xmnpu（worktree 实测，本同步记录镜像后）：`git ls-files sdk/xmnpu` **833** files / **20,910,481** B；`find sdk/xmnpu -type f` **833** files / **20,910,481** B（worktree 内 sdk/xmnpu 无未跟踪产物，find==tracked）；`du -sb sdk/xmnpu` **20,951,161** B（含目录元数据）。
- 基线（main `52b9ddb`，Round 94 同步后）：root tools 298 py；notes 385 md / 388 files；sdk/xmnpu tracked 829 files / 20,832,780 B（`du -sb` 20,873,232 B）。
- SDK 增量：tracked **+4**（`notes/xmnpu-p1-ncl1d-slice-split.md`、`notes/xmnpu-p3-sdk-sync-20261228-r95.md`、`tools/test_xmnpu_onnx_slice1d.py`、`tools/test_xmnpu_onnx_split1d.py`）；镜像更新 6 文件（`tools/xmnpu_lowering.py`、`notes/xmnpu-p1-ncl1d-slice-split.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`）。
- 同步范围：root `README.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p3-sdk-sync-20261228-r95.md`、2 个新 tools/2 个新 notes（含本记录）；SDK `README.md`、`CHANGELOG.md` 与上述 notes/tools 镜像；`diff -q` 校验镜像字节一致。
- **main ff 后口径（main `dff6b0a` 及本校准提交，主仓实测）**：root tools 300 py；notes 387 md / 390 files；sdk/xmnpu tracked 833 files / 20,910,481 B（与 worktree 实测一致）；主仓磁盘 `find sdk/xmnpu -type f` 1565 files / 299,323,844 B、`du -sb sdk/xmnpu` 299,389,646 B——额外 732 文件 / ~278.4MB 为 main 既有 ignored 未跟踪产物（`sdk/xmnpu/artifacts/`、`sdk/xmnpu/tools/npu/out/`），不进入提交、不计入 tracked 口径；worktree 内 `find==tracked`。
- **校准说明**：本记录写入并镜像后，sdk/xmnpu tracked bytes 与 `du` 以 `git add` 实测终值为准（本记录自身字节已计入）；main ff 后按主仓实测校准并补充上文口径（校准提交仅更新本记录及镜像，不改代码）。

## 6. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。
- C 轴 step>1 与负 step fail-closed、多轴拒绝、strided N/L 上限 4096（`rows≤65535`）、零尺寸/段和校验、动态 shape/非常量属性不支持；无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/阈值/默认行为/融合框架/QA/验收口径/模型注册表结论。
- 仅主机 `interpret` 对拍，**未真机验证**；真机冒烟由 lead 另行安排。
- 主仓 ff 与磁盘计数校准在本记录之后由 lead 执行；最终 commit 以 main 实测计数为准。
