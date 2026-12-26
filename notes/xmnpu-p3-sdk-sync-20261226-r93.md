# Round 93 P1 rank-3 NCL Concat1d 集成与 SDK 同步记录（2026-12-26，flash-r93）

> 日期：2026-12-26（Asia/Shanghai）· 分支/worktree：`flash/integrate-r93` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r93` · 基线 main `1dbf705`（Round92 校准提交）· TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r93` · **仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不得写 device proven。

## 1. 背景与集成

- 仅 cherry-pick `qwen/concat1d@fdf545e` 单提交（父 `67acc35`，3 files +894/-1：`tools/xmnpu_lowering.py` +129/-1、`tools/test_xmnpu_onnx_concat1d.py` 32 项新建、`notes/xmnpu-p1-concat1d.md` 138 行新建）；**未 pick 基线 `67acc35`**（= Round90，已在 main）；提交 `8d68359`，diff vs `1dbf705` 为 **3 files +889/-0**（lowering +124、test 627、note 138；上游 `_finish` -1 hunk 已被 R91 Pad1d 等价实现 `nb *= N*W*Cp` 吸收，最终 `nb *= shape[0] * shape[2] * r["Cp"]`）。
- 保留 R91 Pad1d（`_finish` rank-3 NCL sizing、NCL pads 顺序、reflect 仅 L 轴）、R92 证据/验收计数口径（真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标）、R89/R90 ncl1d 链（激活/Add-Sub-Mul、通道偏置、`_ncl1d_const_bias_buf`、`_f32_activation_layout` 14 元组、`_init_state` ncl_lift 消费者七者）；IR registry **87 不变**、`LOWERING_OPS` **49 不变**；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。
- 语义：ONNX **rank-3 NCL `[N,C,L]` f16 `Concat` 主机 lowering**（axis 0=N / 1=C / 2=L；负 axis -1/-2/-3）：全输入 ncl1d 时进入 `_lower_concat_ncl1d`（axis-wise copy2d：axis0 按 N 段、axis1 按 C 段且仅拷贝逻辑 C 通道、输出 `Cp_out=align16(Co)` 重对齐、axis2 按 L 段）；输出保持 ncl1d lifted-ready 元数据，供下游 Conv1d/Pool1d/BN1d/Activation 与 Stage C pack/unpack；**全 NLC 输入保持既有 Concat 路径字节不变**；**NCL/NLC 混用 fail-closed `E_LOWERING`**（不静默重解释）；`_finish` rank-3 NCL 输出 buffer 定尺修复为 `N*L*Cp`（修复 C 轴非对齐时的欠定尺，如 C=10+10=20、12+12=24、L=200）；纯 Concat bit-exact（max error **0**，ATOL_EXACT=1e-6），链式最大误差 **0.00096488**（ATOL_CHAIN=2e-2）；rank-5 `E_LOWERING`、axis 越界 `E_ATTR_VALUE`、维度不匹配 `E_SHAPE_INFER`、零尺寸拒绝。无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/阈值/默认行为/融合框架/QA。

## 2. 本轮改动

- `tools/xmnpu_lowering.py`：`_lower_concat` rank-3 NCL 检测分派 + 新增 `_lower_concat_ncl1d` + `_finish` rank-3 输出 buffer 定尺修复（+124 行净）。
- `tools/test_xmnpu_onnx_concat1d.py`：新增 32 项测试（自包含 numpy fp32 参考 + `GC.interpret` 对拍）。
- `notes/xmnpu-p1-concat1d.md`：上游 138 行 + 本记录 §8（Round93 集成）。
- `notes/xmnpu-toolchain-status.md`：新增 §147。
- `notes/xmnpu-v1-acceptance.md`：新增 Round 93 顶部注、更新时间/SDK 同步行。
- `README.md`：新增 Round 93 节、更新 `notes/` 计数。
- `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`：新增 Round 93 节。
- SDK 镜像：`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_concat1d.py`、`notes/xmnpu-p1-concat1d.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p3-sdk-sync-20261226-r93.md`。

## 3. 证据与验收状态（当前口径，保留 R92）

- Gate M1 **PASS**；验收 1 **PASS**；验收 2/3/4 **PARTIAL**；Gate M4 项1 **PASS**、项2/3/4 **PARTIAL**。
- 真实模型真机通过 = **17 = 15 f16 + 2 int8**（均为 ONNX Model Zoo 真实模型）；P4 **5 个合成非 CNN 单列**（独立 f16 atol=rtol=0.02 设备门禁 5/5），**不计入 17**；`tinyyolov3` = v1 非目标 local fail；23 模型注册表 device_pass 条目 22 = 17 + 5。
- Concat1d 为 **P1 主机支持**：32/32 PASS，纯 Concat max error 0，链式 max error 0.00096488；**未真机验证**，无新 ELF/kernel/runtime/plan ABI，不改 guard/preflight/阈值/默认行为/融合框架/QA。
- 主机回归：见 §4（42 条目 + QA 26/26，全部 RC=0）。

## 4. 主机回归（TMPDIR=`.tmp_flash_r93`，fixtures 仅临时只读 symlink 后删除；全部 RC=0）

- py_compile：PASS
- concat1d：32/32 PASS（纯 Concat max error 0；链式 max error 0.00096488）
- lowering：311/311 PASS
- IR：36/36 PASS
- ncl1d_bcast：38/38 PASS
- ncl1d_act：23/23 PASS
- bn1d：41/41 PASS
- io_ncl1d：52/52 PASS
- gmp1d：76/76 PASS
- globalmaxpool：86/86 PASS
- pool1d：144/144 PASS
- gap1d：111/111 PASS
- conv1d：13/13 PASS
- conv1d_batch：19/19 PASS
- convtranspose1d：30/30 PASS
- ct1d_batch：35/35 PASS
- conv_batch：15/15 PASS
- conv_diag：6/6 PASS
- pad1d：65/65 PASS
- e2e_registry：5/5 PASS
- e2e_model：29/29 PASS
- passes：35/35 PASS
- guard：209/209 PASS
- preflight：65/65 PASS
- runner_preflight：14/14 PASS
- frame_manifest：13/13 PASS
- ULP：2 PASS
- io_cache：17/17 PASS
- memplan：40/40 PASS
- tilegen：190/190 PASS
- convgen：43/43 PASS
- combo：1/1 PASS
- model_lib：8/8 PASS
- onnx_int8：3/3 PASS
- int8_graph_compile：16/16 PASS
- int8_quant_dd：PASS
- int8_qdq：6/6 PASS
- int8_qadd：6/6 PASS
- compile：32/32 PASS
- onnx_conv --local-only：9/9 PASS
- gather_k64：13/13 PASS
- fsr402_scale：PASS
- QA：26/26 PASS（45.3s）

## 5. 计数（worktree 实测；main ff 后以主仓实测校准）

- root：tools **294** py；notes **382** md / **385** files（含本记录）。
- sdk（tracked，worktree）：tools **294** py；notes **382** md / **385** files；`git ls-files sdk/xmnpu` **822** files / **20,680,212** B（git add 后实测）；`find sdk/xmnpu -type f` **821** files / **20,672,993** B（worktree，不含主仓未入库 artifacts）；`du -sb sdk/xmnpu` **20,713,043** B（worktree）。
- 基线（main `1dbf705`，Round92）：root tools 293 py；notes 380 md / 383 files；sdk tracked 819 files / 20,613,237 B；find 1,551 files / 299,026,600 B；du 299,091,678 B。
- SDK 增量：tracked +3（本记录 `notes/xmnpu-p3-sdk-sync-20261226-r93.md`、`tools/test_xmnpu_onnx_concat1d.py`、`notes/xmnpu-p1-concat1d.md`）；镜像更新 5 文件（`tools/xmnpu_lowering.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`）。
- 同步范围：root `README.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p1-concat1d.md`、`notes/xmnpu-p3-sdk-sync-20261226-r93.md`、`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_concat1d.py`；SDK `README.md`、`CHANGELOG.md` 与上述 notes/tools 镜像。
- **主仓 ff 后需再校准**：`find`/`du` 含未入库 artifacts，以 main 实测为准；最后写入同步记录会改变字节，需校准提交收尾。

## 6. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。
- Concat1d 未真机验证；无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/阈值/默认行为/融合框架/QA。
- 主仓 ff 与计数校准在本记录之后执行；最终 commit 以 main 实测计数为准。
