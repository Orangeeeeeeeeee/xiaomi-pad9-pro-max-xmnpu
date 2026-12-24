# 玄戒 O3（Xiaomi Pad 9 Pro Max / yingtian）FSR4 工具链 SDK

本目录是可迁移的交付包：包含把 FSR4 4.0.2 INT8 模型编译为 **TOSA MLIR → VGF**（GPU/NX 路线）的工具与源码、
把同一模型离线编译为 **VPMN NBG**（玄戒 NPU 路线，`npu/`，本轮新增）的工具与产物、
FSR4 模型/权重/参考实现、host 端运行栈（Arm ML 仿真层 + Lavapipe + Scenario Runner）、
设备端 `scenario-runner` 与上机脚本，以及全部技术记录。**真机 GPU/NX 执行已完成**（2026-12-16：320×240 与 1080p 的 VGF 在平板 Mali-G2-Ultra-NX 上经 `VK_ARM_data_graph` 运行成功，设备输出与 host 仿真**逐位一致**；root shell、16 KB 页、`pro_int` 降级均已实测）。NPU 的 FSR4 NBG 编译在真机上逐字节复现，但 **O3 无可用 NBG 执行路径**（`libNPURuntime` 为 O1 遗留 sft ABI，`hpc-rpc.ko` 命令集与 `libxnumd` 匹配），NBG 执行输出全零；O3 NPU 实际栈为 xnnl/mida 预编译 kernel（详见 [docs/final-report.md](docs/final-report.md) §5、§8，`docs/notes/device-vgf-validation.md`、`docs/notes/npu-fsr4-nbg.md` §8）。

**2026-12-18 更新**：xmnpu 自研内核/图工具链已可在 O3 NPU 上跑通 **FSR4 4.0.2 全 14 pass 链**（i8 exact 链真机 64x40–960x544 逐位 0 mismatch；fp8_no_scale 严格链真机 64x40/320x240；真实 Mali pre/post + NPU e2e PSNR 最优 54.84dB）；详见 `xmnpu/README.md` 与 `xmnpu/notes/xmnpu-toolchain-status.md` §16。

**2026-12-24 16:20 P4 健壮性诊断补同步**：`xmnpu/` 完成 `tree-65740fd06fa97ecf`（Round 22；lead；kc-guard3 Team task-25 只读独立复核 PASS）：`--report`/`--segment-report` 写 OSError 改 `E_REPORT`（`--json` 时错误 JSON 到 stdout），错误/诊断 JSON 省略值为 None 的 `node/op/hint` 可选键；`tools/test_xmnpu_robustness.py` 23→39 例（24 定向负例 + 15 固定种子 `0x584D4E5055` ONNX 变异 fuzz；fuzz 13 `E_MODEL_PARSE`/1 `E_SSA`/1 `E_UNSUPPORTED_OP`），新增 `--segment-report` 目录负例与 API `segment_report` 目录 typed `E_REPORT` 断言。主机（16:07–16:15）：robustness **39/39 PASS**（~24 s，`models/reports/p4_robustness.json` 39/39）、compile **29/29**、IR 34/34、guard 209/209、preflight 65/65、QA 26/26（36.4 s）；独立复核 PASS（`notes/xmnpu-guard-review-p4-robustness-r22.md`，150 行，sha256 `6c56e7c1…`）。**未触设备、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。同步 4 tools（更新）+ 5 notes（更新）+ 1 review（新增）+ 同步记录；root/SDK SHA-256 一致；终版 **247 tools / 241 notes.md**（notes/ 244 文件），全 SDK **1,363 文件 / 296,163,129 B**（约 296.2 MB）。剩余：out_dir `compile_report.json`/`segmentation.json` 写失败仍 best-effort（复核 F1）、无随机 plan/ELF 变异与运行期故障注入。详见 `xmnpu/notes/xmnpu-p4-sdk-sync-20261224-robustness.md` 与 `xmnpu/notes/xmnpu-p4-robustness.md`。

**2026-12-24 15:40 P1 ReduceProd 主机 lowering 补同步**：`xmnpu/` 完成 `tree-26132a99ff3de43e`（Round 21；lead 实现；kc-ir Team task-24 只读独立复核 PASS）：P1 Reduce 扩展新增 `ReduceProd` 主机 lowering（`tools/xmnpu_lowering.py` 注册/`_lower_reduce` mode map/dispatch/诊断 hint；`tools/xmnpu_ops.py` `reduce_f16` 增加 `mode=prod`，sum/mean/prod 统一 f32 累加、prod 用 `tile_mul_f32` 配对树无 `1/D`，max/min 仍 f16；`test_xmnpu_lowering.py` 将 `reduce_prod_diag` 改为空间 `{2,3}` keepdims=1 与单轴 W 负值两个数值用例）。支持边界与既有 Reduce 一致：rank-4 NCHW f16 空间 `{2,3}` keepdims 0/1、单轴 `{2}`/`{3}` keepdims=1、空 axes+noop 恒等；其他 axes/全轴/单轴 keepdims=0/NHWC 仍清晰拒绝。主机（15:40）：`xmnpu_ops --selftest` OK；lowering **117/117**（114→117）；IR 34/34；compile 28/28；guard 209/209；preflight 65/65；QA 26/26（34.3 s）。**未触设备、未新增 ELF、未改 guard/preflight 规则或 waiver**；独立复核无 HIGH/MEDIUM、11/11 边界探针。copied 3 tools（更新）+ 4 notes（3 更新 + 1 新复核笔记）+ 同步记录；root/SDK SHA-256 一致；终版 **247 tools / 239 notes.md**（notes/ 242 文件），全 SDK **1,361 文件 / 296,131,774 B**（约 296.1 MB）。边界：仅主机 lowering/interpret，ReduceProd 及 Reduce 其余 axes/模式未真机；既有 ReduceMean 15:14 唯一单窗（仅此 case）、AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 仅纯 VMEM count∈{0,1,2}、CT16 单 case 边界不变。详见 `xmnpu/notes/xmnpu-p1-sdk-sync-20261224-reduceprod.md` 与 `xmnpu/notes/xmnpu-p1-reduce.md` §5。

**2026-12-24 15:20 P1 ReduceMean 空间 axes 唯一真机单窗 PASS 补同步**：`xmnpu/` 完成 `tree-07d640e0c828e652`（Round 20；lead；kc-guard3 Team task-23 只读独立复核 PASS）：在既有 ReduceMean/Sum/Max/Min 主机 lowering 基础上，只验证冻结 f16 rank-4 NCHW `ReduceMean(x[1,3,6,6] f32, axes=[2,3], keepdims=1)→y[1,3,1,1]`。新增 `tools/xmnpu_p1_reduce_device.py`（42046 B，sha256 `dee2e86d…`）与 `tools/test_xmnpu_p1_reduce_device.py`（28255 B，sha256 `0ed4cb48…`，host 35/35 mock/FakeADB）；`--check` strict PASS `waived=88`（4 个既有 stock ELF：dense_cvt/demo_add_copy/demo_add_add/asm_param；无新 ELF/guard 规则/waiver）；preflight PASS `targets=1/plans=1/elfs=4/unwaived=0/waived=88`。**唯一真机单窗 PASS**（attempts=1、retry=false、variant=false，runner/adb rc=0，0.118 s；evidence `artifacts/xmnpu/p1_reduce_static/evidence_reduce_20261224_151450/`；plan 20 nodes/25 edges/29 bufs 7077 B，`out_v_y.bin` 4096 B 前 32 B 逻辑输出 NCHW (1,3,1,1) finite、max_abs=1.0173767805099487e-5、allclose(0.02)=True；boot_id `26dedf3e…` 未变、cleanup ok、无 FROZEN）。回归：reduce runner 35/35、lowering 114/114、IR 34/34、compile 28/28、guard 209/209、preflight 65/65、QA 26/26（35.4 s）。copied 2 tools + 5 notes（新增 `xmnpu-p1-reduce-device.md` 与同步记录；更新 p1-reduce、toolchain §74、acceptance 15:20）；root/SDK SHA-256 一致；终版 **247 tools / 237 notes.md**（notes/ 240 文件），全 SDK **1,359 文件 / 296,110,686 B**。边界：仅此冻结 f16 ReduceMean 空间 axes `[2,3]` keepdims=1 单 case；单轴/keepdims=0/noop、Sum/Max/Min、任意/全轴 axes、ReduceProd、NHWC、N>1/其它 shape、f32、性能、生成内核/Gate M2/M3 未真机/未达；AB2b blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 边界不变。详见 `xmnpu/notes/xmnpu-p1-sdk-sync-20261224-reduce-device.md` 与 `xmnpu/notes/xmnpu-p1-reduce-device.md`。

**2026-12-24 14:38 P1 ConvTranspose CT16 唯一真机单窗 PASS 补同步**：`xmnpu/` 完成 P1 ConvTranspose（stride=1）的 CT16 端到端验证（`tree-0660ddd2eb4d0074` 的 p1-ct）：冻结 f16 3×3 stride1 pad1 C=OC=16 `x[1,16,16,16]→y[1,16,16,16]`，经新 `tools/xmnpu_p1_convtranspose_device.py` **唯一真机单窗 PASS**（evidence `artifacts/xmnpu/p1_convtranspose_static/evidence_ct16_20261224_143457/`；8192 B 全量 NCHW→NHWC 比较 max_abs=0.0036273003、atol/rtol=0.02；guard strict waived=42、preflight targets=1/plans=1/elfs=2 均既有 stock baseline，无新 ELF/规则/waiver）；kc-guard3 只读独立复核 **35/35 + --check PASS**（6 项 Low/Nit 已记录，未运行设备）。测试 `tools/test_xmnpu_p1_convtranspose_device.py` 35/35（全 mock/FakeADB）；回归 CT 22/22、lowering 114/114、IR 34/34、compile 28/28、guard 209/209、preflight 65/65、QA 26/26（34.8 s）。复制 2 tools + 5 notes（3 更新 + 1 新复核笔记 + 同步记录）；root/SDK SHA-256 一致；终版 **245 tools / 235 notes.md**（notes/ 238 文件），全 SDK **1,355 文件 / 296,019,137 B**（约 295.9 MB）。边界：仅此 f16 rank4 stride1 N=1 case；stride>1、output_padding、rank≠4、N>1、动态权重/偏置、性能与 Gate M2/M3 未达；AB2b blocker、loop8/TMA 冻结、S1f 冻结、S1e NOT RUN、E1 边界不变。详见 `xmnpu/notes/xmnpu-p1-sdk-sync-20261224-convtranspose-device.md` 与 `xmnpu/notes/xmnpu-convtranspose.md` §6。

**2026-12-24 13:54 P1 Reduce Mean/Sum/Max/Min 主机 lowering 补同步**：`xmnpu/` 完成 `tree-8abd9d7e670bebba`（Round 17；lead 实现、kc-ir Team task-20/21 独立复核）：`tools/xmnpu_lowering.py:_lower_reduce` 支持 `ReduceMean/ReduceSum/ReduceMax/ReduceMin`（rank-4 NCHW f16）：空间 axes `{2,3}` keepdims 0/1、单轴 `{2}`/`{3}` keepdims=1、空 axes+`noop_with_empty_axes=1` alias（`reduce_noop`）；缺省/全轴、其他 axes、单轴 keepdims=0、`ReduceProd`、NHWC view 清晰拒绝；sum/mean f32 树形累加、max/min f16 树形，`inner>MAX_DIM(65535)` 预检（复核 MEDIUM 修复）。**仅主机解释，未真机**，无新 ELF/plan、无 guard 规则/waiver 变更。主机：lowering **114/114**（99→114）、IR 34/34、compile 28/28、guard 209/209、preflight 65/65、QA 26/26（36.1 s）；独立 numpy 84/84、ORT 16/16、delta PASS。copied 2 tools（更新）+ 5 notes（3 更新 + 2 新增）+ 同步记录；root/SDK SHA-256 一致；终版 **243 tools / 233 notes.md**（notes/ 236 文件），全 SDK **1,351 文件 / 295,923,869 B**（约 295.9 MB）。详见 `xmnpu/notes/xmnpu-p1-sdk-sync-20261224-reduce.md`；AB2b blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 边界与 Gate M2/M3 未达不变。

**2026-12-24 13:05 P1 ConvTranspose（stride=1）主机 lowering 补同步**：`xmnpu/` 完成 P1 ConvTranspose stride=1 子集主机 lowering（`tree-49d79c4c09e76b9d`，Team task-18/19；kc-lower + kc-ir）：`tools/xmnpu_ir.py` 的 `IR_OPS`/`IMPLEMENTED_OPS` 由 75→76（`ConvTranspose`），`tools/xmnpu_lowering.py` 复用既有 Conv 通路（权重空间翻转 + `effK-1-pad` + group/dilation/bias；path `+114`），新增 `tools/test_xmnpu_convtranspose.py` 22 用例（6 数值 + 8 诊断，含 SAME_UPPER/SAME_LOWER）。**仅主机 importer→IR→lowering/interpret，未真机**：主机 CT 22/22、lowering 99/99、IR 34/34、compile 28/28、QA 26/26（34.2 s）；kc-ir 独立复核 PASS（8 组 SAME pads 对照 ORT 逐位一致，max_abs 2.45e-4–2.80e-4），lead ORT 对照 12 组合 max_abs ≤5.99e-4。边界：stride≠1、output_padding≠0、rank≠4、N≠1、动态权重/偏置、权重形状/分组不符、负等效 pad 均拒绝；无新 ELF/plan/evidence/guard 规则/waiver、无设备操作；AB2b blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN 不变。copied 4 tools（3 更新 + 1 新增）+ 5 notes（4 更新 + 1 新增）+ 同步记录；root/SDK SHA-256 一致；终版 **243 tools / 230 notes.md**（notes/ 233 文件），全 SDK **1,348 文件 / 295,883,049 B**（约 295.9 MB）。详见 `xmnpu/notes/xmnpu-p1-sdk-sync-20261224-convtranspose.md`。

**2026-12-24 12:35 P1 Gather K>64 单窗真机 PASS 补同步**：`xmnpu/` 完成冻结单 case `k70_f16_rank4_1x1x1_outer_inner1` 的唯一真机单窗（2026-12-24 12:22:12）：plan `8a4afa6f…` 4 节点/3 边 = 2×stock `gatherHalfTmaSt`（K=64、6）+ 2×DemoAdd copy2d，Y 4096 B。新增 `tools/xmnpu_p1_gather_k64_device.py`（720 行）与 `tools/test_xmnpu_p1_gather_k64_device.py`（376 行，**25/25 PASS**）；kc-guard3 只读独立复核 PASS；`--check` PASS `strict=True errors=0 warnings=0 infos=0 waived=163`（仅既有 baseline waiver；无新 ELF/guard 规则/waiver）。**真机 PASS**：evidence `artifacts/xmnpu/p1_gather_k64/evidence_gather_k64_20261224_122212/`；attempts=1、retry=false、adb/runner rc=0/0（0.104 s），out 4096 B 前 140 B == expected sha `289cbc11…`、尾 3956 B 全零；health/boot_id `26dedf3e…` 未变、cleanup OK、无 FROZEN。回归：host 25/25、前端 Gather 13/13+诊断、guard 209/209、preflight 65/65、QA 26/26（34.8 s）。copied 2 tools + 7 notes（新增 `xmnpu-guard-review-gather-k64.md` 与同步记录；更新 `xmnpu-gather-k64.md` §6、`xmnpu-guard.md` §9.67、toolchain §70、acceptance 12:35、roadmap）；root/SDK SHA-256 一致；终版 **242 tools / 228 notes.md**（notes/ 231 文件），全 SDK **1,345 文件 / 295,843,233 B**（约 295.9 MB）。边界：只证明此 f16 rank4 K=70 单 case；其他 K>64 shape/i8、运行时 Gather/Scatter、GEMM、TMA 计数循环/loop8、Gate M2、AB2b blocker、S1f 冻结、S1e NOT RUN 均不变。详见 `xmnpu/notes/xmnpu-p1-sdk-sync-20261224-gather-k64-device.md`。

**2026-12-24 11:54 P1 Gather K>64 前端多段化（主机/guard，未真机）**：`xmnpu/` 完成 `tools/xmnpu_onnx_min.py` 的 `Frontend._emit_gather_k64`（+63/-2；K≤64 保持单节点，K>64 对物理非末轴 rank≤5 先 `layout_transpose`，每 64 索引一段 stock `gather`，`layout_channel_concat` 拼回，必要时逆转置；`layout_*` 由既有 `expand_ir` 展开）。新增 `tools/test_xmnpu_onnx_gather_k64.py`（13 用例 + 1 诊断；f16/i8、rank1/4、axis0..3、负 axis、K=65/70/130、K=64 回归、Conv→Gather C/H K=70；最大展开 213 节点）：**13/13 + 诊断 OK**；既有 gather 12/12、layout 30/30、QA 26/26、guard 209/209、preflight 65/65。lead 用既有 stock ELF 临时 root 对 13 个生成 plan 逐个跑 guard：**13/13 strict PASS（errors=0）**，仅既有 baseline waivers（单例 waived=163），无新 ELF/guard 规则/waiver。**未真机执行**；单 stock gather 仍限 K≤64，K>65535 或非末轴 rank>5 不支持，运行时索引 Gather/Scatter、AB2b blocker、S1f 冻结/S1e NOT RUN、loop8/TMA 计数循环冻结均不变。copied 2 tools（更新 onnx_min、新增测试）+ 4 notes（新增 `xmnpu-gather-k64.md`；更新 toolchain §69、acceptance 11:50、roadmap）+ 同步记录；root/SDK SHA-256 一致；终版 **240 tools / 226 notes.md**（notes/ 229 文件），全 SDK **1,341 文件 / 295,774,080 B**（约 295.8 MB）。无设备操作，无新 ELF/plan。详见 `xmnpu/notes/xmnpu-p2-sdk-sync-20261224-gather-k64.md`。

**2026-12-24 11:20 xmnpu v1.0 Round 13 验收口径校准**：`xmnpu/` 纯文档校准（无工具/设备操作；`tree-97fbfd4fe938f497`），修正 acceptance 中 `reduce_anyd` 行带化后已 8/8 真机 PASS（2026-12-22 18:37、旧大 R fail-closed、本地 406/406）仍被记为本地 360/360 候选的矛盾，并在 guard/E1 笔记/toolchain 注明审查笔记登记时 `ca36d3e0…` 与回填终版 `e8a89a59…` 的哈希时间差；copied 6 notes（5 更新 + 同步记录），无 tools 改动；root/SDK 逐文件 SHA-256 一致；终版 **239 tools / 224 notes.md**（notes/ 227 文件），全 SDK **1,338 文件 / 295,742,261 B**（约 295.7 MB）。离线回归：reduce_anyd 406/406、guard 209/209、preflight 65/65、QA 26/26。S1f 冻结、S1e NOT RUN、AB2b blocker、loop8/TMA 计数循环冻结与 E1 边界不变。详见 `xmnpu/notes/xmnpu-p2-sdk-sync-20261224-reduce-calib.md`。

**2026-12-24 11:09 P4 ORT CPU 主机基线 23 模型补同步**：`xmnpu/` 新增主机 ONNX Runtime CPU 基线工具 `tools/xmnpu_ort_baseline.py`（1286 行，sha256 `02a48aa1…`）与 `tools/test_xmnpu_ort_baseline.py`（601 行，sha256 `87c68ebd…`），笔记 `notes/xmnpu-ort-baseline.md`（178 行，sha256 `958a6d20…`）；报告 `models/reports/ort_cpu_baseline.json`（7,922 行 / 213,212 B，sha256 `6b21ade4…`，generated_at `2026-12-24T02:59:49Z`）**不随 SDK 同步**。配置主机 Linux x86_64 / i5-10400F / Python 3.11.2 / ORT 1.32.0 CPUExecutionProvider、1/1 线程、warmup=2/iterations=5、固定 golden 输入，**23/23 ok**、`failure_classes={}`；golden 诊断 match=21、reference_golden_diff=2（mobilenetv2_int8 max_abs 2.242024、shufflenetv2_int8 1.206800，ReferenceEvaluator int32 golden 差异，仅诊断不记失败）；tinyyolov3 在 ORT CPU 可运行但 xmnpu importer 的 Loop 限制不变。lead 独立复核 26/26 单测（10.488 s）、`--check` 23/23 ready、全量重跑 23/23 ok 及 SHA 一致；无设备操作。**主机 CPU f32 与设备 f16 p4_bench 不可直接相除算加速比**；仍缺 ORT GPU/xnnl/手写/同精度设备 A/B 与逐算子/内存剖析。copied 2 tools + 5 notes（新增 ort 笔记与同步记录，更新 toolchain §67、acceptance 11:05、p4-bench 指针）；终版 **239 tools / 223 notes.md**（notes/ 226 文件），全 SDK **1,337 文件 / 295,730,043 B**（约 296.0 MB）。S1f 冻结、AB2b blocker、loop8/TMA 计数循环冻结与 E1 边界均不变。详见 `xmnpu/notes/xmnpu-p4-sdk-sync-20261224-ort.md`。

**2026-12-24 10:39 P2 TMA 字段复核 + E1 纯 VMEM 三档真机/guard 登记补同步**：`xmnpu/` 完成 guard 登记（`counted_loop_v1` + 3 exact plan SHA/ELF 绑定）与三次独立单窗真机 **count 0/1/2 PASS** 的离线回填（out sha `e0b5711a…`/`f47c4f46…`/`b0630829…` == expected，全部 attempts=1、无重试、health/boot `26dedf3e…` 未变、cleanup OK、无 FROZEN），并同步 TMA `f00/f10` 字段复核（996 引用/992 可定位、B box8 blocker 维持、旧“强相关”降级）。copied 6 tools + 9 notes + 1 同步记录：新增 `xmnpu_p2_e1_vmem_loop.py`、`xmnpu_p2_e1_vmem_loop_run.py` 及测试、`xmnpu-p2-e1-vmem-loop.md`、`xmnpu-guard-review-e1-vmem-loop.md`、`xmnpu-p2-tma-cfg-decode.md`；更新 guard/test、guard/ab2b/next/static/toolchain-status/acceptance 等 notes；终版 **237 tools / 221 notes**（notes/ 224 文件），全 SDK 1,333 文件 / 295,620,085 B（约 295.4 MB）。回归：QA 26/26、guard 209/209、preflight 65/65、E1 271/271 + run 17/17、gemm static 1145/1145 + device 74/74、AB0 250/250 + device 66/66、AB1a 454/454、AB1b 342/342、AB2a 269/269、registry 3/3。边界：E1 仅纯 VMEM count∈{0,1,2}，不外推 count>2、TMA/3 描述符 setup、loop8/TMA 循环或通用 GEMM/Gate M2；`loop8`/TMA 循环继续冻结，AB2b blocker、S1f 冻结、S1e NOT RUN 不变。详见 `xmnpu/README.md` 顶部、`xmnpu/CHANGELOG.md` 与 `xmnpu/notes/xmnpu-p2-sdk-sync-20261224-e1.md`。

**2026-12-24 09:42 P2 loop8 E0 语义补齐文档补同步**：`xmnpu/` 仅补同步文档（copied 4 篇 notes + 1 篇同步记录，无 tools/测试改动）：新增 `xmnpu/notes/xmnpu-p2-loop8-e0.md`（34,308 B，sha `d91a034d…`）、更新 `xmnpu-toolchain-status.md` §64、`xmnpu-v1-acceptance.md` 09:46 校准、`xmnpu-p2-loop8-analysis.md` 补记，新增同步记录 `xmnpu/notes/xmnpu-p2-sdk-sync-20261224-e0.md`；终版 **233 tools / 217 notes**（notes/ 220 文件），全 SDK 1,325 文件 / 295,433,319 B（约 295.4 MB）。E0 复核：d44/02 对 TMA A 通路必需但精确条件/副作用未解，d4c/02 谓词/zero-trip 未证，d02/13 的 0/满/异常未证；copyKernel 为纯 VMEM 32 词先例，TMA 与 d02/13 stock 交集为 0；loop8 与任何 TMA 运行时计数循环继续冻结、未登记，最小后续为另行 tree 的纯 VMEM E1。离线验证 QA 26/26、guard 204/204、preflight 65/65。详见 `xmnpu/CHANGELOG.md`、`xmnpu/README.md` 顶部与 `notes/xmnpu-p2-sdk-sync-20261224-e0.md`。

**2026-12-24 09:10 P2 AB2b B box8 离线 blocker 文档补同步**：`xmnpu/` 仅补同步文档（copied 4 篇 notes + 1 篇同步记录，无 tools/测试改动）：新增 `xmnpu/notes/xmnpu-p2-gemm-ab2b.md`（13,888 B，sha `ebf0bcf0…`）、更新 `xmnpu-toolchain-status.md` §63、`xmnpu-v1-acceptance.md` 09:10 校准与 `xmnpu-p2-gemm-next.md` 进展补记，新增同步记录 `xmnpu/notes/xmnpu-p2-sdk-sync-20261224-ab2b.md`；终版 **233 tools / 215 notes**（notes/ 218 文件），全 SDK 1,323 文件 / 295,389,015 B（约 295.4 MB）。AB2b（3 描述符 B box8，M=1,K=8,N=512 f32）离线调查按 fail-closed 判 **blocker**：195 个 `.xkg/.plan`（167 含 TMA）、1,900,273 个 3-TMA node、5,700,819 个 TMA 参数项，P3[1] box rows 全=1；唯一 `tma:b` 3 描述符实例 demo.plan/AB2a 均 box1；f00/f10 17–18 bit CFG 未解，不能推出 B box8；无候选/无 AB2b SHA/无 guard 登记/无预检/无真机窗口，不改变 S1f 冻结与 S1e NOT RUN。解除需解 CFG 或权威 3 描述符 B box8 参考 ELF/plan，之后先无 ALU 搬运控制、再 K=8 累加，C_SETUP 8 行/M=8 独立。离线验证 QA 26/26、guard 204/204、preflight 65/65。详见 `xmnpu/CHANGELOG.md`、`xmnpu/README.md` 顶部与 `notes/xmnpu-p2-sdk-sync-20261224-ab2b.md`。

**2026-12-23 更新**：`xmnpu/` 已完成 v1.0 P0–P4 源文件与笔记两轮主同步（17:51:42、22:34:59）及 R1c 收尾/barrier 补同步（2/5 文件，末次 23:07:32），截至 2026-12-23 为 206 tools / 192 notes（含 `xmnpu-p4-sdk-sync-20261223.md`），记录见 `xmnpu/CHANGELOG.md` 与 `notes/xmnpu-p4-sdk-sync-20261223.md`；`tools/`、`notes/`、`src/` 与工作区一致，`artifacts/` 仍为 12-18 旧快照，`models/` 不随 SDK 同步。当前能力与诚实差距见 `xmnpu/README.md` 顶部「2026-12-24 R1c cache-flush 增量同步」与「2026-12-23 终版同步」及 `xmnpu/notes/xmnpu-p4-noncnn.md`、`xmnpu/notes/xmnpu-v1-acceptance.md`、根 `README.md`。

**2026-12-24 更新**：`xmnpu/` 完成 R1c cache-flush 补同步（02:11:48，copied 5：runner 源码 2 路径、`test_xmnpu_kgraph_runner_cli.py` 19/19、`xmnpu-p3-runner-r1.md` §4.16 与 `xmnpu-toolchain-status.md` §51；新增 `xmnpu-p4-sdk-sync-20261224.md`），终版 206 tools / 193 notes、runner 源码与工作区一致。生产 runner `xmnpu_kgraph_run_r1c_flush`（sha `e3fd69a2…`）2026-12-24 02:03 通过 1080p 62 段 / 185,541 节点 14/14 逐位等于 R0 baseline（host_wall 44.425 s）；R1c 仍 opt-in、默认推荐 R2，旧仅 barrier/无 barrier 版本勿用于共享 alias 全图；新二进制/evidence 不随 SDK 同步。记录见 `xmnpu/CHANGELOG.md` 与 `notes/xmnpu-p4-sdk-sync-20261224.md`。

**2026-12-24 P4 非 CNN 更新**：`xmnpu/` 完成 P4 非 CNN 补同步（02:51:42，copied 4：新增 `xmnpu_noncnn_device.py`（60,075 B，sha `bf22054e…`）与 `test_xmnpu_noncnn_device.py`（16,521 B，sha `54138d59…`，root host mock 13/13），更新 `xmnpu-p4-noncnn.md`（32,865 B，sha `35abf967…`）与 `xmnpu-toolchain-status.md` §52（107,837 B，sha `4ca07e4d…`）；runner 源码无新增改动），终版 **208 tools / 194 notes**（新增 `xmnpu-p4-sdk-sync-20261224-noncnn.md` 8,481 B，sha `69fbab5c…`）。5 个仓库内合成非 CNN 模型（`wide_deep_rec`、`attn_pool`、`mlp_tabular`、`seq_tagging_mlp`、`embedding_lookup`）于 2026-12-24 02:44–02:45 单帧真机 **5/5 PASS**（runner exit 0、`compare.fail_count=0`、health before/after 与 cleanup 正常；M1 f16 默认 `atol=rtol=0.02`，输出 max_abs 3.48e-5–7.50e-4；`wide_deep_rec`/`seq_tagging_mlp` max_ulp 119/16 未满足 strict ≤2 ULP，且均为**合成模型、非公开真实模型**）。边界：plan/device outputs/evidence 与二进制不随 SDK 同步；SDK 无 `models/`，模型回归需回根工作区（SDK 副本的 fixture `--prepare` 会报 `E_MODEL_LIB_MISSING`）；结果与限制见 `notes/xmnpu-p4-noncnn.md` §11、`notes/xmnpu-toolchain-status.md` §52、`notes/xmnpu-p4-sdk-sync-20261224-noncnn.md`。

**2026-12-24 P4 23 模型 e2e 更新**：`xmnpu/` 完成 e2e 注册表补同步（03:15，copied 4：`tools/xmnpu_e2e_model.py`（177,688 B，sha `b7f7fdc1…`）、`tools/test_xmnpu_e2e_model.py`（87,628 B，sha `5b6c24f2…`）、`notes/xmnpu-p4-noncnn.md`（35,021 B，sha `96e390f2…`）、`notes/xmnpu-toolchain-status.md` §53（109,901 B，sha `b3bd0099…`），并新增 `notes/xmnpu-p4-sdk-sync-20261224-e2e23.md`）。统一 e2e registry 为 **23 模型**（原 18 + 5 个非 CNN；`EXTENDED_MODELS=18`、`TARGET_MODELS=5` 与默认 `--models` 保持 M1 5 个），非 CNN 以 `suite=extended` 仅进入 host compile/interpret/dry-run 元数据，**未并入 v1 的 15/18 device 验收矩阵**（真机仍走 `tools/xmnpu_noncnn_device.py` 独立门禁）；终版 **208 tools / 195 篇 notes**（notes/ 198 文件，全 SDK 1,284 文件约 294.4 MB）。验证：root e2e 29/29、noncnn 52/0、noncnn_device 13/13、QA 26/26；SDK e2e 9/29（20 项因 SDK 缺 `models/` 与 ELF 资产，属环境边界）；`--list-models` root/SDK 均 23 条。根 `models/reports/p4_noncnn_matrix.json` 仅根仓库更新（5 模型 tolerance `declared=true`），`models/` 与 artifacts 不随 SDK 同步；无设备操作、无 runner/ELF/guard 改动。详见 `xmnpu/CHANGELOG.md`、`xmnpu/README.md` 顶部与 `notes/xmnpu-p4-sdk-sync-20261224-e2e23.md`。

**2026-12-24 P4 CI 注册表门禁更新**：`xmnpu/` 完成 CI 注册表门禁与文档校准补同步（03:25，copied 3：新增自包含 `tools/test_xmnpu_e2e_registry.py`（6,119 B，sha `f0642a5a…`，3/3，无 models/ONNX/golden/ELF 依赖，校验 23 模型 manifest/registry 一致性、M1 5 / extended 18 划分、P4 5 非 CNN 声明与 `--list-models` 23 条）；更新 `notes/xmnpu-p4-noncnn.md`（35,701 B，sha `f9da2ef…`）与 `notes/xmnpu-toolchain-status.md` §54（111,243 B，sha `4b0b62ff…`）；新增 `notes/xmnpu-p4-sdk-sync-20261224-ci.md`），终版 **209 tools / 196 篇 notes**（notes/ 199 文件，全 SDK 1,286 文件，约 294.4 MB）。`.github/workflows/xmnpu-local-ci.yml`（host-local 接入 registry 3/3，完整 e2e 仅在基线模型资产存在时条件运行；YAML `safe_load` 与 11 run 块 `bash -n` 通过）与 `models/README.md` §9 仅根仓库，不入 SDK。本轮离线、无设备操作、无 runner/ELF/guard 改动；已确认 5 个非 CNN 未并入 v1 的 15/18 device 矩阵，`models/` 不随 SDK 同步（SDK 无 `models/` 时模型测试需回根工作区）。

**2026-12-24 控制流诊断修复更新**：`xmnpu/` 完成控制流诊断修复补同步（copied 4：`tools/xmnpu_onnx_importer.py`（225,872 B，sha `a7312ea2…`）、`tools/test_xmnpu_ir.py`（144,393 B，sha `431358b5…`）、`notes/xmnpu-op-gap-audit.md`（26,277 B，sha `b5f16d9a…`，头部/§7.6 记录更新）与 `notes/xmnpu-toolchain-status.md` §55（112,636 B，sha `52f450c2…`）；新增 `notes/xmnpu-sdk-sync-20261224-diag.md`）。`tinyyolov3` 的 `Loop` 带 `body` GraphProto 时改为清晰 `E_UNSUPPORTED_OP`（保留 node/op 与控制流 hint），不再误报 `E_ATTR_VALUE`；仅调整 importer 诊断顺序，控制流仍为 v1 非目标。终版 **209 tools / 197 篇 notes**（notes/ 200 文件，全 SDK 1,287 文件，约 294.4 MB）。验证：root IR 34/34、QA 26/26、noncnn 52/0、e2e 29/29；SDK IR 34/34（真实模型用例因 SDK 无 `models/` 跳过）。无设备操作、无 runner/ELF/guard 改动。

**2026-12-24 03:52 验收口径校准与夹具隔离更新**：`xmnpu-v1-acceptance.md` 更新为 2026-12-24 口径（§0 一页结论；§1–§5 标为 2026-12-22 历史快照），`xmnpu-toolchain-status.md` 增 §56；两处 guard/preflight 基线夹具改用空临时 `elf_root` 隔离，避开 P4 evidence 的 `convSplitHW.elf` 副本（生产 guard/preflight 语义未改）。copied 4：acceptance（60,409 B，sha `55e3425e…`）、toolchain-status（114,646 B，sha `fb4b37ed…`）、`test_xmnpu_guard.py`（341,815 B，sha `1f0afb6b…`）、`test_xmnpu_preflight.py`（80,397 B，sha `273a7e63…`）；记录追加至 `xmnpu/notes/xmnpu-sdk-sync-20261224-diag.md`，无新增文件。终版仍 **209 tools / 197 篇 notes**（notes/ 200 文件，全 SDK 1,287 文件 / 294,399,553 B）。离线验证：guard 184/184、preflight 65/65、QA 26/26、e2e 29/29、e2e registry 3/3、noncnn 52/0、noncnn device mock 13/13；无设备操作。

**2026-12-24 05:31 P2 GEMM 探针（S1i/AB0）更新**：`xmnpu/` 完成 P2 探针补同步（copied 21：新增 `xmnpu_p2_gemm_ab.py`/`xmnpu_p2_gemm_ab_device.py`/`xmnpu_p2_gemm_ab_run.py` 与 3 个配套测试；更新 `xmnpu_guard.py`/`test_xmnpu_guard.py` 与 `xmnpu_p2_gemm_static*.py` 及测试；新增 5 篇 S1i/loop8/AB0/guard review 笔记、更新 guard §9.61–§9.62、P2 gemm static §18、toolchain-status §57–§58、acceptance；新增同步记录 `xmnpu/notes/xmnpu-p2-sdk-sync-20261224.md`）。S1i（8 行独立逐行乘积探针）真机单窗 04:50 PASS（out 16384 B sha `ff0d6581…`）；AB0（真实 A·B M=3,K=2,N=512 f32 预打包 A；guard 登记 `gemm_probe_ab0_f32`，19 policy-only waiver）唯一真机单窗 05:23:43 PASS，out[0:6144] sha `c49be999…`、runner rc=0（0.108 s），health/boot/cleanup ok，rows3..7 未定义未比较；AB0 仍为最小静态探针、Gate M2 未达，AB1a/AB1b/更大 M,K 与 f16/int8 性能未做。`loop8` 仍 fail-closed、device NOT RUN。终版 **219 tools / 203 篇 notes**（notes/ 206 文件，全 SDK 1,299 文件约 294.7 MB）；离线回归 guard 192/192、preflight 65/65、AB0 250/250、AB0 device 66/66、AB0 run 6/6、gemm static 1145/1145、gemm static device 74/74、registry 7/7、QA 26/26，`xmnpu_p2_gemm_ab_device.py --check` PASS；artifacts/ELF/plan/evidence 与 models 不随 SDK 同步。
**2026-12-24 P2 AB1b 真机探针更新**：`xmnpu/` 完成 P2 AB1b 补同步（07:22，copied 13：新增 `xmnpu_p2_gemm_ab1b.py`、`test_xmnpu_p2_gemm_ab1b.py`、`xmnpu_p2_gemm_ab1b_run.py`、`test_xmnpu_p2_gemm_ab1b_run.py`；更新 `xmnpu_guard.py`/`test_xmnpu_guard.py` 与 4 篇 notes（guard §9.64 真机回填、p2-gemm-next、toolchain-status §60、acceptance 07:20 校准）；新增 `xmnpu-guard-review-gemm-ab1b.md`、`xmnpu-p2-gemm-ab1b.md` 与同步记录 `xmnpu/notes/xmnpu-p2-sdk-sync-20261224-ab1b.md`）。AB1b（M=8,K=7,N=512 f32 静态顺序累加，576 词；A 窗口 rows0..6=B、row7 A 标量 k-major；全 8 行 16384 B）guard 独立复核登记 `gemm_probe_ab1b_f32`（waived=74）后，由专用 runner 于 2026-12-24 07:13:24 单窗真机 **PASS**（`evidence_ab1b_20261224_071324`，out[0:16384] sha `2d33285c…`==expected，attempts=1 无重试，runner rc=0，health/boot/cleanup 正常）；AB1b 仍为静态探针，AB2（3 描述符/更大 K/动态 gather）与 f16/int8/性能、Gate M2 未达；`loop8` 仍 fail-closed、device NOT RUN。终版 **227 tools / 209 篇 notes**（notes/ 212 文件，全 SDK 1,313 文件约 295.1 MB）；离线回归 guard 200/200、preflight 65/65、AB1b 342/342、AB1b run 9/9、AB0 250/250、AB1a 454/454、gemm static 1145/1145、gemm static device 74/74、registry 7/7、e2e 29/29、noncnn 52/0、noncnn device mock 13/13、QA 26/26，`xmnpu_p2_gemm_ab1b_run.py --check` PASS（waived=74）；`artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK 同步。详见 `xmnpu/CHANGELOG.md`、`xmnpu/README.md` 顶部与 `notes/xmnpu-p2-sdk-sync-20261224-ab1b.md`。

**2026-12-24 P2 S1g 计数读隔离真机探针更新**：`xmnpu/` 完成 P2 S1g 补同步（08:56，copied 5 篇 notes + 1 篇同步记录，无 tools 改动：`xmnpu-guard.md` §9.56 补记、`xmnpu-p2-gemm-static.md` §19、`xmnpu-p2-loop8-analysis.md` E2 完成、`xmnpu-toolchain-status.md` §62、`xmnpu-v1-acceptance.md` 08:54 校准、`xmnpu-p2-sdk-sync-20261224-s1g.md`）。S1g（`gemm_probe_static_s1g_f32`，static8 保留 word8 d44，A_SETUP 后 word35 插入 `d02/13 0x6004` count read；160 词、4 参数、box 512×8）guard §9.56 已登记（strict waived=18）后，由 lead 于 2026-12-24 08:49:03–08:49:04 唯一真机单窗 **PASS**（`evidence_s1g_20261224_084903`，out[0:16384] sha `06d97fbc…`==expected，attempts=1 无重试，health/boot/cleanup 正常）；结论仅隔离 word8 d44 归因，不证明 A_SETUP 前 count read、非零 count、分支/回边、zero-trip 或 loop/TMA 循环体；`loop8` 仍 fail-closed、S1e 仍 device NOT RUN。离线回归 QA 26/26、guard 204/204、preflight 65/65、gemm static 1145/1145、gemm static device 74/74、AB2a 269/269；终版 **233 tools / 213 notes**（notes/ 216 文件，全 SDK 1,321 文件 295,366,214 B 约 295.4 MB）。`artifacts/`、ELF/plan/evidence 与 `models/` 不随 SDK 同步。

**2026-12-24 P2 AB2a 真机探针更新**：`xmnpu/` 完成 P2 AB2a 补同步（08:33，copied 13：新增 `xmnpu_p2_gemm_ab2.py`、`test_xmnpu_p2_gemm_ab2.py`、`xmnpu_p2_gemm_ab2_run.py`、`test_xmnpu_p2_gemm_ab2_run.py`；更新 `xmnpu_guard.py`/`test_xmnpu_guard.py` 与 4 篇 notes（guard §9.65 真机回填、p2-gemm-next、toolchain-status §61、acceptance 08:33 校准）；新增 `xmnpu-guard-review-gemm-ab2.md`、`xmnpu-p2-gemm-ab2.md` 与同步记录 `xmnpu/notes/xmnpu-p2-sdk-sync-20261224-ab2a.md`）。AB2a（3 描述符 DemoAdd ABI，M=8,K=1,N=512 f32，128 词；slots 0/2/4 + u32 6/7/8、box 512×1 + dispatch=8、B 8 行复制、全 8 行 16,384 B）guard 独立复核登记 `gemm_probe_ab2a_3desc_f32`（strict waived=11）后，由专用 runner 于 2026-12-24 08:27:28 单窗真机 **PASS**（`evidence_ab2a_20261224_082728`，out[0:16384] sha `e751b161…`==expected，attempts=1 无重试，health/boot/cleanup 正常）；`test_xmnpu_p2_gemm_ab2.py` 269/269、runner 9/9；B 行复制掩盖 B 映射、A rows2/3 ±0，未证明 B box8、3 描述符 8 行 C_SETUP、K=8 累加、动态 gather、f16/int8、性能或 Gate M2；`loop8` 仍 fail-closed、device NOT RUN。终版 **233 tools / 212 篇 notes**（notes/ 215 文件，全 SDK 1,320 文件 / 295,350,488 B，约 295.3 MB）；离线回归 guard 204/204、preflight 65/65、AB2a 269/269、AB2 runner 9/9、AB1a 454/454、AB1b 342/342、AB0 250/250、AB0 device 66/66、gemm static 1145/1145、gemm static device 74/74、registry 7/7、QA 26/26，`xmnpu_p2_gemm_ab2_run.py --check` PASS（waived=11）；`artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK 同步。详见 `xmnpu/CHANGELOG.md`、`xmnpu/README.md` 顶部与 `notes/xmnpu-p2-sdk-sync-20261224-ab2a.md`。

**2026-12-24 06:34 P2 AB1a 真机探针更新**：`xmnpu/` 完成 P2 AB1a 补同步（copied 12：新增 `xmnpu_p2_gemm_ab1.py`、`test_xmnpu_p2_gemm_ab1.py`、`xmnpu_p2_gemm_ab1_run.py`、`test_xmnpu_p2_gemm_ab1_run.py`；更新 `xmnpu_guard.py`/`test_xmnpu_guard.py` 与 4 篇 notes（guard §9.63 真机回填、p2-gemm-next、toolchain-status §59、acceptance 06:32 校准）；新增 `xmnpu-guard-review-gemm-ab1a.md`、`xmnpu-p2-gemm-ab1.md` 与同步记录 `xmnpu/notes/xmnpu-p2-sdk-sync-20261224-ab1a.md`）。AB1a（M=8,K=1,N=512 f32，A 窗口 T=9 4B uniform offset/2 描述符/4 参数，全 8 行 16384 B）guard 独立复核登记 `gemm_probe_ab1a_f32`（waived=26）后，由专用 runner 于 2026-12-24 06:29:10 单窗真机 **PASS**（`evidence_ab1a_20261224_062910`，out[0:16384] sha `086e8886…`==expected，attempts=1 无重试，runner rc=0，health/boot/cleanup 正常）；AB1b（K=7 累加）与 AB2（3 描述符/更大 K）未实现/未验证，Gate M2 未达；`loop8` 仍 fail-closed、device NOT RUN。终版 **223 tools / 206 篇 notes**（notes/ 209 文件，全 SDK 1,306 文件约 294.9 MB）；离线回归 guard 196/196、preflight 65/65、AB1a 454/454、AB1a run 8/8、`xmnpu_p2_gemm_ab1_run.py --check` PASS、registry 3/3、QA 26/26；`artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK 同步。

## 1. 目录结构

| 路径 | 内容 |
|---|---|
| `tools/fsr4/` | `lower_tosa.py`（FSR4→TOSA MLIR 编译器）、`tosa_mlir.py`、`nxhost.py`、`fsr4_ref.py`（NumPy 参考）、`parse_hlsl.py` / `extract_weights.py`（HLSL 前端）、WGSL 后备路径（`wgsl_plan.py`、`fsr4_wgsl.wgsl`、`wgsl_run.py`、`compare_wgsl.py`）、`build.py`、`run_full.py`、`validate_tosa.py`、`test_quant.py`、`model.json`、`weights/*.bin`、`tests/*.npz` |
| `tools/model-converter` | Arm Model Converter 0.10.0 包装脚本（经 Ubuntu 24.04 loader 运行） |
| `tools/{mlvenv,ubuntu2404,sr10,emul10,mc09}` | host 工具链：Python 3.11 venv（model_converter + numpy + cmake + ninja）、Ubuntu 24.04 运行库、Scenario Runner 0.10.0、Arm ML 仿真层 0.10.0、Model Converter 0.9.0 |
| `nx/hostrun.sh` | host 端运行 Scenario Runner 的封装（Lavapipe + 仿真层） |
| `nx/build-android/` | 设备端 `scenario-runner`（aarch64，API 35）、`libscenario_runner_jni.so` |
| `out/fsr4_yingtian/` | 1080p / 320×240 的 `fsr4_*.tosa.mlir`、`fsr4_*.vgf`、`manifest_*.json`、`validation_*.json`，以及 `device_run/`（真机输出 `device_out_{320x240,1080p}.npy`、`device_validation_1080p.json`） |
| `npu/` | 玄戒 NPU 离线 NBG 编译工具链（49 MB）：`README.md`、`bin/`（aarch64 `fsr4_timvx_gen`/探针）、`src/`、`scripts/`（`gen_fsr4_timvx.py`、`make_rootfs.py`）、`lib/`（`libtim-vx.so`+厂商编译期库）、`include/`、`out/`（`fsr4_64x40.nbg`、`fsr4_1080p.nbg`、`manifest_npu.json`）、`notes/npu-fsr4-nbg.md` |
| `npu/fsr412_lite/` | FSR 4.1.2 Lite 的 O3 NPU + Mali Vulkan 端到端实现（可迁移）：`fsr412_lite_pipeline` 源/二进制（2400 帧 29.0 ms≈34.45 fps）、`fsr412_lite_frameloop`、`fsr412_lite_npu`、`data/*.spv`、`lite_weights.bin`、`lite_in_960x540.rgba16f`、参考实现与对比脚本、`README.md`、`fsr412-lite-frameloop.md`；一键安装脚本见 `device/install_fsr412_lite.sh` |
| `xmnpu/` | 玄戒 O3 NPU 自研通用内核编译器 / 图工具链（**2026-12-24 R1c cache-flush + P4 非 CNN 真机 5/5 + e2e 23 模型注册表与 CI 注册表门禁 + 控制流诊断修复 + 验收口径校准增量快照 + P2 AB1b/AB2a 真机探针 + P1 ConvTranspose（stride=1）主机 lowering，约 295.9MB（243 tools / 230 notes）**）：`README.md`（当前状态与全部命令）、`tools/`（ELF/汇编/内核库/图编译器/ONNX 前端/FSR4 链/fp8/e2e/非 CNN 模型库/非 CNN 真机门禁/CI 配套测试）、`src/` 运行器源码、`notes/` 专题笔记（含 `xmnpu-toolchain-status.md` §1–§71、`xmnpu-p4-noncnn.md`、`xmnpu-p4-sdk-sync-*.md`、`xmnpu-sdk-sync-*.md`）、`artifacts/`（ELF/JSON/日志/PNG，不含 tmp；仍为 12-18 旧快照）、`CHANGELOG.md`（各轮同步差异；`models/` 不随 SDK 同步） |
| `out/fsr4_yingtian_npu/` | 与 `npu/out/` 相同（NPU NBG 与 manifest 的工作区侧副本） |
| `device/` | `make_scenario.py`、`make_input.py`、`run_on_device.sh`、设备端步骤说明 |
| `docs/` | `final-report.md` 与 `notes/*`（模型结构、前端语义、TOSA 验证、GPU/NX 栈、NPU 逆向、ROM 盘点、网络调研等） |

## 2. 模型 I/O 合同

- 输入 tensor `NHWC_inputs`：`VK_FORMAT_R16_SFLOAT`，形状 `[1,H,W,8]`。7 个有效通道：
  `2*Y_current-1, 2*Y_history-1, color_distance, 2*recurrent0-1, 2*recurrent1-1, 2*recurrent2-1, 2*recurrent3-1`；
  第 8 通道必须为 0。
- 输出 tensor `__out`：`VK_FORMAT_R16_SFLOAT`，形状 `[1,H,W,8]`：
  `model_filter0..3, recurrent0..3`（FSR4 4.0.2 INT8 balanced 的输出语义）。
- 本图**不含** `pre.hlsl`（7→16 通道下采样）与 `post.hlsl`（模型滤波/显示输出）；它们是 ZN/显示阶段。
- 分辨率要求：H、W 为 8 的倍数（1080p、320×240 已验证；40×64 仅用于逐 pass 测试）。

## 3. host 快速开始（无需平板）

```bash
cd <sdk>
# 端到端：加载参考输入 → 生成 14-pass 整链 MLIR → 必要的话转换 VGF → host 运行 → 对比参考
tools/mlvenv/bin/python tools/fsr4/run_full.py \
  --ref tools/fsr4/tests/fsr4_ref_64x40_seed0.npz \
  --workdir /tmp/sdk_test --emit-vgf /tmp/sdk_test/fsr4_64x40.vgf \
  --report /tmp/sdk_test/report.json
# 预期（约 5–10 s）：ndiff 19763/20480 (96.499%)、maxdiff 0.8125、mean 0.03953、snr_db 约 29.57
```
（`run_full.py` 内部：`lower_tosa.Lowerer().make_model_graph(H0=H,W0=W)` → 写 MLIR → `nxhost.convert` 调用 `tools/model-converter` →
`nxhost.host_run` 调用 `nx/hostrun.sh` → 读 `out/__out.npy` 与参考对比。）

重建 1080p 交付物（MLIR + VGF + manifest）：
```bash
tools/mlvenv/bin/python tools/fsr4/build.py --h 1080 --w 1920 --outdir out/fsr4_yingtian \
  --report out/fsr4_yingtian/validation_1080p.json
```
单独使用 Model Converter：
```bash
tools/model-converter --tosa-flatbuffer \
  --input out/fsr4_yingtian/fsr4_1080p.tosa.mlir \
  --output /tmp/fsr4_1080p.vgf --require-static-shape
```
逐 pass 验证（40×64，14 个 pass 分别建图运行并对比参考上游张量）：
```bash
tools/mlvenv/bin/python tools/fsr4/validate_tosa.py --ref tools/fsr4/tests/fsr4_ref_64x40_seed0.npz \
  --workdir /tmp/tosaval
```
> 运行环境：tools/mlvenv 里的 Python 3.11 + numpy 2.4.6；需要系统有 `/usr/share/vulkan/icd.d/lvp_icd.json`（Mesa Lavapipe）。
> 首次读参考 NPZ 时注意 `tools/fsr4/fsr4_ref.py` 的 `--input` 约定为 `(H,W,7)` fp16。

### 3.1 WGSL 后备路径（CPU Vulkan 验证，未在 Mali 真机跑过）
```bash
tools/mlvenv/bin/python tools/fsr4/wgsl_run.py --w 64 --h 40 --seed 0   # wgpu-py + lavapipe，输出 tools/fsr4/tests/fsr4_wgsl_64x40.npz
tools/mlvenv/bin/python tools/fsr4/compare_wgsl.py                       # 与 NumPy 参考的逐 pass 对比
```
64×40 全 14 pass 与参考逐字节一致；320×240 仅 1 个舍入边界 tie 点差 1 LSB（级联后 pass13 mean|d|=0.0052）。
WGSL 路径未做 Android 端封装，不是主交付路线；真机已实测接受 `pro_int` 下的 f32 pass，此路仅作后备。

### 3.2 NPU 离线 NBG 编译（玄戒 VIP9000，已编出 FSR4 NBG，未执行）
`npu/out/` 已含用设备厂商 VeriSilicon OVXLIB 1.2.19 编译器 + 开源 TIM-VX 1.2.22 在 host（qemu-aarch64 + `rom/` 库）生成的 FSR4 NBG：
`fsr4_64x40.nbg`（417,360 B）、`fsr4_1080p.nbg`（6,307,384 B；VPMN 1.33、layer_count=56、product `0x1000002b`）。
复现与上机说明见 [npu/README.md](npu/README.md) 与 `npu/notes/npu-fsr4-nbg.md`；需要 `tools/fsr4/`、`tools/mlvenv/`、`tools/android-ndk-r27c/`、`tools/qemu-root/` 与 `rom/` 的工作区布局（本 SDK 可提供前二者与 `rom/` 的镜像路径；NDK/qemu 为外部工具）。

### 3.3 xmnpu 自研通用内核编译器 / 图工具链（2026-12-17 快照；最新状态见 `xmnpu/README.md`）
以下为早期快照摘要；conv/gather/量化/生成式内核/19 模型真机等大量能力（2026-12-18–12-23）已补齐或修正，以 [xmnpu/README.md](xmnpu/README.md)、`xmnpu/CHANGELOG.md` 与 `xmnpu/notes/` 为准。`xmnpu/` 是 O3 NPU（libxnumd/libxnnl 栈）自研 `.mida` 内核与图编译器的可迁移快照，详见 [xmnpu/README.md](xmnpu/README.md) 与 `xmnpu/notes/xmnpu-compiler-architecture.md`、`xmnpu/notes/xmnpu-toolchain-status.md`。
- **已实现**：ELF/ABI/loader/runner（64/64 模块 round-trip、`--selftest` 6/6）；汇编器与 ISA 字段（11 个基础内核 29/29 真机逐字节 PASS）；
  tile 内核库 f32/f16/u8 × add/sub/mul/min/max/copy（18 个 ELF，18/18 PASS）及 abs/not/relu/clamp 配方；
  多 block 配方（P1={W,R,1}、P2={W,R,1,1}、P3={W,1,1,1}、dispatchDim[0]=R、bit22=0，17/17 PASS，R=16..8192 即 32 KB..16 MB）；
  图编译器（JSON IR → `xmnpu_kgraph_run --plan` + numpy 参考 fnv64；5 节点混合 dtype 图与 64 KB 大图真机全 MATCH，graph-launch 1.087–1.474 ms）；
  与 xnnl 节点同 subgraph 混排（19/19 PASS）。
- **真机吞吐**：3-buffer 稳态 8 MB(R=4096) ~1.54–1.65 ms ≈ 15.3 GB/s；2 MB 1.18 ms；16 MB 3.59 ms；launch 固定 ~1 ms；
  对照 stock copyKernel 65 KB 14.2–14.8 ms（4.4 MB/s）。
- **未实现/未解**：conv/dwconv、量化转换（CVT/ROUND）、gather/scatter、transpose/pad/concat/归约等算子级原语；
  d00 标量、600 f32 SUB 原生编码、f16 SUB、mode=2、602 b4=04–09/33/34、512 b3=0x13、slot≥6、W>512、f16/u8 NaN/Inf；
  runner 尚未接 dmabuf/arena 零拷贝（copyin 性能）；缺跨节点融合/常驻 kernel 以摊薄 launch。
- **复现入口**（需 adb root + `/data/local/tmp/fsr4_npu/.devlock` 排他锁；无设备仅可编译/生成）：
  `python3 xmnpu/tools/xmnpu_kernels_tile_test.py --serial 192.168.233.158:5555 --bench`、
  `python3 xmnpu/tools/xmnpu_multiblock_test.py --serial 192.168.233.158:5555 --bench --big`、
  `python3 xmnpu/tools/test_xmnpu_graph_tile.py --serial 192.168.233.158:5555`。

## 4. 设备端（GPU/NX 已在真机验证；以下为复现方式）

详见 [device/README.md](device/README.md)。简要步骤：
```bash
# 1) 生成输入与场景（host）
tools/mlvenv/bin/python device/make_input.py --h 1080 --w 1920 --seed 0 --out /tmp/fsr4dev/NHWC_inputs.npy
cp nx/build-android/scenario-runner nx/build-android/libscenario_runner_jni.so \
   out/fsr4_yingtian/fsr4_1080p.vgf /tmp/fsr4dev/
python3 device/make_scenario.py --vgf /tmp/fsr4dev/fsr4_1080p.vgf \
   --input /tmp/fsr4dev/NHWC_inputs.npy --h 1080 --w 1920 --out /tmp/fsr4dev/scenario.json
# 2) 推送到平板并运行（需要 adb 设备）
device/run_on_device.sh /tmp/fsr4dev
```
**真机实测结果（2026-12-16，Mali-G2-Ultra-NX MC16，Android 17 / API 37，16 KB 页）**：`scenario-runner` 经 `VK_ARM_data_graph` / `VK_ARM_tensors` 执行成功，驱动仅提示 neural accelerator statistics 特性未启用（仅统计不可用）；本图 p0 的 f32 conv/mul 与 p13 的 f32 cast/mul/cast 均被 `pro_int` 路径接受。
- 320×240：设备输出 (1,240,320,8) fp16，与 host 仿真**逐位一致**（与 NumPy 参考 ndiff 96.4964%、maxdiff 1.2236、SNR 29.22 dB）；会话内存 4,915,200 B。
- 1080p：设备输出 (1,1080,1920,8) fp16，与 host 仿真**逐位一致**（与参考 ndiff 96.5965%、maxdiff 1.6343、MSE 0.004268、SNR 28.96 dB）；会话内存 132,710,400 B。
- 耗时：1080p setup（资源+会话，含着色器编译）首次约 2.97 s；单次 dispatch→写回 171 ms（含 fence 与 33 MB 写回）；10 条排队 dispatch 共 456 ms（≈45.6 ms/帧、≈22 fps）。设备负载高时 setup 可增至约 36 s；**排队勿超过 10 条 dispatch**（50 条使进程 RSS 达约 4.8 GB 并卡在 futex）。
- 操作要点：设备 USB 接 Mac 时先在 Mac 上 `adb tcpip 5555`，host 用 `adb -s 192.168.233.158:5555`（或改用 USB 直连）；所有文件在 `/data/local/tmp/fsr4_vgf`，`LD_LIBRARY_PATH=/data/local/tmp/fsr4_vgf:/vendor/lib64:/system/lib64`。详见 `docs/notes/device-vgf-validation.md`。

## 5. 验证状态与限制（务必阅读）

- 逐 pass：9/14 与参考**逐位一致**；p02 4/10240、p04 1/5120、p09 13/5120 元素差 ±1 int8 LSB；p13 25% 元素差 ±1 fp16 ULP（max 0.015625）。
- 整链：1080p 与参考 SNR ≈ 28.96 dB、mean |err| ≈ 0.0395、max ≈ 1.63；这是 int8 逐层重量化把舍入边界差异放大的结果，**不是图错误**。
- host 运行用的是 Arm 官方仿真层（TOSA 语义）+ Lavapipe（CPU Vulkan），1080p host 耗时 14.4 s（仅作参考）。
- **真机验证已完成（GPU/NX）**：驱动接受 `pro_int` 下的 f32 pass，Android 17/16 KB 页上 `scenario-runner` 正常运行，320×240 与 1080p 设备输出与 host 仿真逐位一致（§4）。p0 的 fp16 累加顺序在 64×40 上无差异；1080p/320×240 按参考语义验证。
- 未包含：pre/post 阶段、4.1.0/fp8 模型、4.1.1 GPU DP4a 回退。
- NPU 路线：FSR4 全 14 pass 已离线编译为 NBG（`npu/out/`），且在**真机**上逐字节复现 64×40 NBG（417,360 B，sha256 `d9a1afb5…`；需把设备 root-only 的 `libNNVXCBinary.so`/`libOvx12VXCBinary.so` 可读副本加入 `LD_LIBRARY_PATH`）；但设备上 `fsr4_timvx_run` 报 `Compile=1 / Run=1` 而输出全零。根因：`libNPURuntime.so`（`VIPLite … xring_o1.0`，tag `mnne_runtime`）为 O1 遗留 sft ABI，`Network::Create` 对 `/dev/hpc-rpmsg` 的 ioctl `0xc03c5800` 返回 ENOTTY，无 `/dev/ocm-buf`；O3 内核 `hpc-rpc.ko` 命令集与 `libxnumd.so` 匹配，O3 NPU 实际执行栈为 `libxnumd`+`libxnnl`（预编译 kernel，xnnl/mida 图 API）。FSR4 若要在 O3 NPU 上运行，需改走 xnnl 图 API（`xnnlConv*` 等 ABI 尚未逆向，未完成）；详见 `docs/notes/npu-fsr4-nbg.md` §8。

## 6. 来源与许可

- 模型来源：`Uklosk/FidelityFX-SDK-2.0.0`（Arm FidelityFX SDK 2.0.0 镜像，MIT），FSR4 4.0.2 INT8 balanced。
- 工具链：Arm ML for Vulkan（`ai-ml-sdk-model-converter` 0.10.0、`ai-ml-emulation-layer-for-vulkan` 0.10.0、Scenario Runner、VGF、NX-101 固定 revision 的第三方源码）。
- 本包中的自研代码（`tools/fsr4/lower_tosa.py` 等）按工作区原有许可使用；`fsr4_ref.py` / `parse_hlsl.py` 由本项目的子代理编写。
