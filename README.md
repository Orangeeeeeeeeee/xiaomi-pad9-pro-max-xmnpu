# 小米平板 9 Pro Max（玄戒 O3 / yingtian）逆向与 FSR4 工具链

> 内部研究项目归档。本仓库是工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` 的整理快照：保留源脚本、逆向/设计笔记、报告、自研内核与测试，剔除了 ROM、Android NDK/交叉工具链、厂商二进制库、虚拟环境以及大型中间数据（清单见文末）。

## 项目概览

目标设备：**小米平板 9 Pro Max**（玄戒 O3 / `yingtian`，系统 HyperOS `OS4.0.21.0.XBMCNXM`，Android 17 / API 37，16 KB 页）。

- **GPU**：Arm Mali-G2-Ultra NX（DDK `Avalon-r56p0-15bet0`），驱动暴露 `VK_ARM_data_graph` + `VK_ARM_data_graph_instruction_set_tosa` + `VK_ARM_neural_accelerator`；官方 NX 路线为 TOSA MLIR → Model Converter → VGF → Scenario Runner。
- **NPU**：VeriSilicon VIP9000（`VIP9000NANOQI_MP6_PID0X1000002B`），小米/玄戒软件栈为 `libxnumd.so`（mida）+ `libxnnl.so`（bellv100 图 API，65 个 `.mida` ELF / 686 个预编译 kernel）；设备同时带 VeriSilicon OVX/TIM-VX 闭包。
- **约束**：bootloader 锁定，仅通过 KernelSU/root 写 `/data/local/tmp`，不修改任何系统分区；真机操作串行持 `.devlock`。

## 主要成果

| 阶段 | 成果 | 状态 |
|---|---|---|
| 系统逆向与 GPU/NX 路线 | ROM 解包（`OS4.0.21.0.XBMCNXM`）；FSR4 4.0.2 INT8 balanced 14 pass TOSA→VGF 编译与 GPU 真机运行，输出与 host 仿真逐位一致 | 已完成（报告见 `docs/final-report.md`、`notes/device-vgf-validation.md`） |
| FSR4 4.1.2 Lite 全 NPU 链（xnnl） | 自研图编译器/运行时 V4–V7 slim、双缓冲异步零拷贝；540p/1080p 真机 bit-exact，540p 一发约 14–20 ms（440 MHz CU4P5） | 已完成；代码/笔记见 `tools/npu/`、`notes/fsr412-lite-*`、`notes/o3-npu-*`、`sdk/npu/` |
| xmnpu 通用内核/图编译器逆向 | ELF/ISA/loader 逆向、98 个自研 tile 内核（copy/ALU/CVT/quant/tile/TMA/多 block）、`xmnpu_graph_compiler.py`、ONNX 前端、stock raw conv（group/C=16/32/64、SDP 布局、per-channel OC≤224、bias）、Gather、Slice、fp8 quant/dequant | 已完成；SDK 快照 `sdk/xmnpu/`，笔记 `notes/xmnpu-*` |
| FSR4 4.0.2 / 4.1.x 移植 | 精确路线 full chain：960x544 与 **1920x1080** 均真机 14/14 逐位 PASS（1080p：62 段自动分段 + packed plan 118,404,990 B，167.9 s，设备 14 输出 element/byte mismatch=0、fnv64==ref）；快速路线（64x40/480x360/640x480 + temporal3）；fp8 4.0.2 严格链（64x40、320x240 真机 PASS） | 已完成（2026-12-22 1080p 真机 PASS；见 `notes/xmnpu-fsr402-full-chain.md` §11.5、`notes/xmnpu-p3-memory.md` §4） |
| 通用 ONNX 编译器（v1.0 P0–P4） | 路线图 `notes/xmnpu-general-compiler-roadmap.md`。P0：IR v2、18 模型库、`xmnpu_compile` CLI、守卫、QA 26/26。P1：**M1 15/15 真实模型真机 PASS**（18 模型库 15 个 device PASS，2 个 int8 与 tinyyolov3 另列；15/18 报告 `models/reports/m1_*.json`）；conv 几何修复、布局/池化/逐点/缺失算子、int8 语义 lowering+interpret 与 exactconv/merge/DD 单节点真机 v480 PASS；**int8 整图真机 PASS**（mobilenetv2_int8 / shufflenetv2_int8 终版 plan 113,337,583 B / 47,400,113 B；22:21–22:25 真机单窗 diff=0、max_abs=0；修复 gate const bundle `--in-file`、memplan written-const pin 与 xpad/copy2d 行广播 TMA 截断；per-tensor QDQ、QLinearConv/Add/MatMul/QGAP、Reshape/Transpose/Concat/Split、MaxPool u8、ReduceMean f32 已覆盖，未覆盖形状/属性受控 E_INT8_* 拒绝）。P2：TileIR v1/v2/row_fallback 真机 PASS（v2b 8/8），reduce_anyd 生成器 **8/8 真机 PASS**（R>7 行带化修复，rb2 R=600 452 节点；旧大 R ELF fail-closed），`--tile-backend tileir`（googlenet/densenet121 真机 PASS）、alu_loop 计数循环真机 PASS；tma_loop P-L2a v2a 失败已 fail-closed 冻结；**v5 static8 与 v5safe chain1..8 真机 PASS**（2026-12-23：static8 stock unary 8 行几何+`movi_v v10=1.0f`+8×ABS→ADD；v5safe 同一 ELF 静态链 N=1..8 逐位一致、最多 9 buffer/8 节点 shared 0x20000；loop8 仍 offline-only（E0 语义复核见 `notes/xmnpu-p2-loop8-e0.md`：d44 必需但条件/副作用未解、d4c 谓词/zero-trip 未证、d02/13 0/满/异常未证；TMA 计数循环仍冻结，纯 VMEM E1 另立 tree-e567ae9465fb4ded））；gemm 静态探针 S1（13:26）、S1b（14:30）、S1c_b（16:09）、S1c_c（16:10）真机 FAIL 并 fail-closed 冻结；S1c a（3 参数/u64@slot4）真机 PASS 排除参数布局因子；根因收窄为 word8 `d02/13` count read（b）+ S1b 数据体 a00 T=4/5/TMA-sync-MUL（c）；S1d 真机 PASS（word47 low 0x7000 为 S1c_c 根因）、S1f 真机 FAIL（word8 d44 不可删，已冻结）、S1e 未跑、**S1g 后补真机单窗 PASS**（2026-12-24 08:49，保留 d44 后 A_SETUP 插 count read，全 8 行 16384 B == expected，`evidence_s1g_20261224_084903`；仅隔离 S1c_b 的 d44 归因，不证明循环）；**E1 纯 VMEM count=0/1/2 三档真机单窗 PASS**（guard 登记 exact ELF/3 plan，`artifacts/xmnpu/p2e1_device/evidence_e1_count{0,1,2}_20261224_*`；仅 stock copyKernel VMEM，不证明 TMA/loop8）、S1h 真机 PASS（仅 row0 探针数据）；**S1i 真机 PASS**（8 行独立逐行乘积 probe，`evidence_s1i_20261224_045010`）；**AB0 真实 A·B 探针真机 PASS**（M=3,K=2,N=512 f32，预打包 A；仅比较 rows0..2 的 6144 B，`evidence_ab0_20261224_052343`）；**AB1a 真机 PASS**（M=8,K=1,N=512 f32，A 窗口 T=9 4B uniform 偏移/2 描述符/4 参数，全 8 行 16384 B；guard 登记 `gemm_probe_ab1a_f32`（waived=26），`evidence_ab1a_20261224_062910`；专用 runner `tools/xmnpu_p2_gemm_ab1_run.py`）；**AB1b 真机 PASS**（M=8,K=7,N=512 f32 静态顺序累加，576 词；A 窗口 rows0..6=B、row7 A 标量 k-major；guard 登记 `gemm_probe_ab1b_f32`（waived=74），`evidence_ab1b_20261224_071324`，全 8 行 16384 B 逐字节 == expected；专用 runner `tools/xmnpu_p2_gemm_ab1b_run.py`）；**AB2a 真机 PASS**（3 描述符 DemoAdd ABI，M=8,K=1,N=512 f32，128 词，box 512×1 + dispatch=8，全 8 行 16,384 B；guard 登记 `gemm_probe_ab2a_3desc_f32`（waived=11），`evidence_ab2a_20261224_082728`，out sha `e751b161…` == expected；专用 runner `tools/xmnpu_p2_gemm_ab2_run.py`；B 8 行复制掩盖 B 映射、full AB2 未实现）；AB2b B box8 离线判 blocker（无 3 描述符 B box8 字段/实例证据；未生成候选、未登记、未上机，见 `notes/xmnpu-p2-gemm-ab2b.md`）；loop8 仍 offline-only；详见 `notes/xmnpu-guard-review-gemm-s1x.md`、`notes/xmnpu-p2-gemm-static.md` §17–§18、`notes/xmnpu-p2-gemm-ab.md` §10、`notes/xmnpu-guard-review-gemm-ab0.md`、`notes/xmnpu-p2-gemm-ab1.md` §10、`notes/xmnpu-guard-review-gemm-ab1a.md`、`notes/xmnpu-p2-gemm-ab1b.md` §10、`notes/xmnpu-guard-review-gemm-ab1b.md`、`notes/xmnpu-p2-gemm-ab2.md` §10、`notes/xmnpu-guard-review-gemm-ab2.md`、`notes/xmnpu-p2-loop8-analysis.md`。P3：常驻 runner R1b 根因=32k handle 耗尽；**R2 `--reuse-stream` 1080p 单帧与 R2M 多帧真机 PASS**（2026-12-23：单帧 62 段重建 graph+exec，14/14 与 R0 逐位一致；R2M `--frames 3` 3 帧×14/14 逐位一致、host_wall 285.8 s；每帧仍重建 62 段，run 后 destroyed 非默认；R1c `--reuse-subgraph` 1500 节点链 split=256 前 512 B 错配根因=subgraph 缺 kernel→kernel barrier（§4.13/§4.14）；修复后 `xmnpu_kgraph_run_r1c_barrier` sha `d8d6f1ed…` 单窗（23:03，§4.15）baseline R2 + splits 256..3000 全部 4096 B 逐字节 PASS；1080p 共享 alias 全图仍需 cache flush——生产 runner 每节点 barrier 后追加 `midaSubgraphAddCacheFlushNode`（l1c=4/l2c=2/cache_type=20；`--reuse-subgraph-no-cache-flush` 仅 ablation，R1P 增 `cache_flushes_added`），`xmnpu_kgraph_run_r1c_flush` sha `e3fd69a2…` 于 2026-12-24 02:03 通过 62 段/185,541 节点 14/14 逐位等于 R0 baseline（host_wall 44.425 s），R1c 仍 opt-in、默认推荐仍 R2，旧仅 barrier/无 barrier 版本勿用于共享 alias 全图）。自动分段 62 段（无手工 `--split-nodes` 规避）、通用 liveness memplan（精确 kernel 读写几何 + fail-closed 写覆盖证明后默认内存 6093→1482 MB，**4.11×**；`--memplan-regions` 为兼容别名；15/15 本地 e2e 逐位一致，新默认/新证明真机抽验 6/6 PASS（mnist/mobilenetv2/densenet121 base vs `--memplan` 逐位一致，`models/reports/p3_memplan_spotcheck_2.json`））、IO 优化 1080p 260.7→196.2 s（-24.7%）、960 46.7→36.7 s（-21.4%）。P4：15/15 统一真机队列复验 PASS、bench/健壮性、验收文档与打包收尾；**P4 ORT CPU 主机基线 23/23**（ONNX Runtime 1.32.0 CPU、单线程、f32、固定 golden；`models/reports/ort_cpu_baseline.json`、`notes/xmnpu-ort-baseline.md`；2 量化仅 ReferenceEvaluator 诊断；与设备 f16 `p4_bench` 不可直接比）；**P4 非 CNN/异形状补齐**：新增 5 个仓库内合成的非 CNN/异形状 ONNX 模型（MLP、小注意力、宽深、序列标注、嵌入查表；来源/许可 `models/sources.json`），P1 f16 `compile+interpret` **5/5**（`tools/test_xmnpu_noncnn.py` 52/52、`models/reports/p4_noncnn_matrix.json`；ORT CPU golden），并完成**真机单窗 5/5 PASS**（`tools/xmnpu_noncnn_device.py --run-device`；M1 f16 `atol=rtol=0.02` 门控，max_abs 3.48e-5–7.50e-4，`wide_deep_rec`/`seq_tagging_mlp` max_ulp 119/16 仅诊断、非 strict ≤2 ULP；证据 `artifacts/xmnpu/p4_noncnn/`、`notes/xmnpu-p4-noncnn.md` §11；5 个为合成模型，不冒充公开真实模型）；本地 CI 骨架 `.github/workflows/xmnpu-local-ci.yml`（2026-12-24：host-local 自包含回归新增 `tools/test_xmnpu_e2e_registry.py` 3/3，完整 e2e 29 项仅在未入库基线模型资产存在时条件运行） | 基本完成：验收状态与差距见 `notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-final.md`、`notes/xmnpu-toolchain-status.md` §20–§69；P1 Gather K>64 前端多段化主机 interpret 13/13 + 13/13 plan guard strict PASS（未真机，单 stock gather 仍限 K≤64；见 `notes/xmnpu-gather-k64.md`） |

## v1.0 验收现状（2026-12-24 11:50 校准）

- **已达成**：≥15 个真实 ONNX 模型真机通过（18 模型库中 15/15 f16 真机，误差见 `notes/xmnpu-p4-final.md`；另新增 5 个非 CNN/异形状合成模型已完成主机 `compile+interpret` 5/5 与**真机单窗 5/5 PASS**——`tools/xmnpu_noncnn_device.py`，M1 f16 `atol=rtol=0.02`，非 strict ≤2 ULP，详见 `notes/xmnpu-p4-noncnn.md` §11）；FSR4 4.0.2 1920x1080 真机逐位 14/14；自动分段与通用内存规划；IO 优化下降 21–25%；reduce_anyd 行带化 8/8 真机 PASS；int8 mobilenetv2/shuffle 整图真机 0 mismatch；R2 `--reuse-stream` 1080p 单帧与 R2M `--frames 3` 多帧真机逐位 PASS；R1c cache-flush 版 1080p 14/14 真机 PASS（仍 opt-in，默认推荐 R2）；QA 26/26、guard 209/209、preflight 65/65、本地全部测试通过（含 AB2a、AB2b 离线 blocker、E1 三档真机单窗 PASS；主机 ORT CPU 23 模型基线 23/23 ok，见 `notes/xmnpu-ort-baseline.md`）；`xmnpu_compile` CLI/API 与本地模型库/报告体系可用；P4 非 CNN 模型库/CI 文档见 `notes/xmnpu-p4-noncnn.md`、`models/README.md` §9、`.github/workflows/xmnpu-local-ci.yml`。
- **部分达成/已知差距**（诚实口径，详见 `notes/xmnpu-v1-acceptance.md` 与再审计 `notes/xmnpu-generality-audit.md`）：M2 生成式内核覆盖逐点/量化/reduce（含 row_fallback、行带化）与计数循环，但 GEMM/Conv 仍由手写/stock 内核与 exactconv 承担、生成内核性能未达 70–80% 量化对比；TMA/GEMM 探针：v5 static8 与 v5safe chain1..8 真机 PASS；v2a/v3a/P-G1 count=1、gemm S1/S1b/S1c_b/S1c_c 真机 FAIL 并 fail-closed 冻结；S1c a PASS（参数布局无害），根因收窄到 word8 `d02/13` count read 与 S1b 数据体（a00 T=4/5 + TMA-sync-MUL），S1d PASS（word47 根因收敛）/S1f FAIL 冻结/S1h PASS（仅 row0 探针数据）/S1i PASS（8 行独立逐行乘积 probe）/AB0 PASS（真实 A·B M=3,K=2,N=512 f32，预打包 A；仅比 rows0..2 6144 B）/AB1a PASS（M=8,K=1,N=512 f32，A 窗口 T=9 4B uniform 偏移/2 描述符/4 参数，全 8 行 16384 B，guard waived=26）/AB1b PASS（M=8,K=7,N=512 f32，576 词 K=7 静态顺序累加，row7 A 标量打包，全 8 行 16384 B，guard waived=74）/AB2a PASS（3 描述符 DemoAdd ABI，M=8,K=1,N=512 f32，128 词，box 512×1+dispatch=8，全 8 行 16,384 B，guard waived=11）；AB2b B box8 离线判 blocker（TMA cfg-decode 复核 996 引用/992 可定位，无 3 描述符 B box8 字段/实例证据；未生成候选、未登记、未上机）；S1e 未跑、S1g 后补 PASS（count-read 隔离，不证明循环），loop8 offline-only（REJECT，fail-closed）；E1 纯 VMEM guard 登记后 count=0/1/2 三档真机 PASS（仅 stock copyKernel VMEM，不外推 TMA 计数循环）；M3 内存本地已达 4.11×（6093→1482 MB，15/15 本地 e2e 逐位；新默认 memplan 真机抽验 6/6 PASS：mnist/mobilenetv2/densenet121 base vs `--memplan` 逐位一致；旧 regions 实验 5.03× 真机 FAIL、默认关闭），融合（`conv_affine` 仅 opt-in）与异步流水仍未交付；常驻 runner R2 `--reuse-stream` 单帧与 R2M `--frames 3` 多帧 1080p 已真机逐位 PASS；R1c `--reuse-subgraph` 的 1500 节点链 split=256 错配根因=缺 kernel→kernel barrier，r1c_barrier 单窗 baseline+7 splits 全逐位 PASS，但 1080p 共享 alias 全图需在每节点 barrier 后追加 cache flush：生产 `xmnpu_kgraph_run_r1c_flush` sha `e3fd69a2…` 于 2026-12-24 02:03 通过 62 段/185,541 节点 14/14 逐位等于 R0 baseline（host_wall 44.425 s，`test_xmnpu_kgraph_runner_cli.py` 19/19）；R1c 仍为 opt-in、默认推荐 R2，旧仅 barrier/无 barrier 版本勿用于共享 alias 全图；int8 mobilenetv2/shuffle 整图真机 PASS（diff=0、max_abs=0；gate const bundle/memplan written-const pin/xpad copy2d 行广播修复后，终版 plan 113,337,583/47,400,113 B；QAdd/QMM/QGAP/QDQ 切片与整图离线 0 mismatch；shuffle 已覆盖 per-tensor QDQ/QLinearConv/Add/MatMul/QGAP/Reshape/Transpose/Concat/Split/MaxPool u8/ReduceMean f32，其余形状受控拒绝；严格 DD 量化内核已 3 探针真机 PASS，仅覆盖该 3 个 plan/输入）；P4 非 CNN 5 模型已完成主机 compile/interpret 5/5 与**真机单窗 5/5 PASS**（`tools/xmnpu_noncnn_device.py`；M1 f16 `atol=rtol=0.02` 门控，证据 `artifacts/xmnpu/p4_noncnn/`；`wide_deep_rec`/`seq_tagging_mlp` max_ulp 119/16 仅诊断，strict ≤2 ULP 未通过；5 个为合成模型不计入公开真实模型；e2e 注册表已统一为 23 模型，原 18 + 这 5 个以 suite=extended 仅入 host compile/interpret/dry-run 元数据，不入 15/18 device 验收矩阵，真机仍走独立 `xmnpu_noncnn_device.py` 门禁；P0 旧前端仍拒 f32 Gather）；P1 Gather K>64 前端多段化完成离线主机 interpret 13/13+诊断与 13/13 生成 plan guard strict PASS（仅既有 stock ELF baseline waivers，无新 ELF/guard 规则），但**未真机执行**；单 stock gather 仍限 K≤64，K>65535 或非末轴 rank>5 不支持，运行时索引 Gather/Scatter 未变。
- **设备与安全**：KernelSU 软件 root、bootloader 锁定；只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`，串行 `.devlock` + timeout + preflight + 前后健康检查；所有真机结果均带 boot_id/uptime 证据，设备全程未重启。

## 目录结构

- `notes/`：226 篇逆向、设计与测试笔记（建议从 `notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-generality-audit.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-fsr402-full-chain.md`、`notes/xmnpu-general-compiler-roadmap.md` 开始）。
- `docs/final-report.md`：阶段总报告；`sdk/final-report.md` 为带 SDK 路径的副本。
- `models/`：模型库与基准（18 个基线 + 5 个 P4 非 CNN/异形状；`models/README.md`、`models/models.json`、`models/sources.json`、`models/reports/`；`onnx/`、`prepared/`、`golden/` 等大文件按仓库策略不随库保存，导出/下载命令见 README 与 `models/download_models.py`）。
- `.github/workflows/`：`xmnpu-local-ci.yml` Linux runner 本地回归骨架（覆盖无设备/无私有工具链的 guard/preflight/QA 与 `test_xmnpu_e2e_registry.py` 3/3 子集；完整 e2e 仅在基线模型资产存在时条件运行；真机步骤标注需设备/NDK，默认不跑）。
- `tools/`：自研工具、内核生成器与测试。
  - `xmnpu_*.py` / `test_xmnpu_*.py`：xmnpu ISA、ELF、汇编、内核、图编译器、ONNX 前端、FSR4.0.2/FP8/K1、conv/gather/SDP/quant 测试等（主机模式 + `--verify` 真机模式）。
  - `tools/fsr4/`：FSR4 HLSL 解析、NumPy 参考实现（int8 balanced / FP8）、pre/post GLSL 参考与 GPU e2e demo。
  - `tools/npu/`：早期 xnnl 图编译器/运行时与 xnnl/GPU 方案（C++ 运行时源码在 `src/`，`out/`、编译产物不随仓）。
  - `tools/fsr412/`：Lite 方案小脚本。
- `sdk/`：交付快照（`sdk/README.md`、`sdk/xmnpu/`、`sdk/npu/` 与 `sdk/device/`）；2026-12-23 已完成 xmnpu 源文件/笔记两轮主同步（17:51:42、22:34:59）及 R1c 收尾/barrier 补同步，2026-12-24 完成 R1c cache-flush 补同步（runner 源码 2 路径、`test_xmnpu_kgraph_runner_cli.py`、两篇 notes）、P4 非 CNN 真机 5/5 补同步（新增 noncnn 门禁工具/测试、更新两篇 notes；runner 无改动）、P4 23 模型 e2e 注册表补同步（更新 e2e 工具/测试与 3 篇 notes；runner 无改动）、P4 CI 注册表门禁补同步（新增 `test_xmnpu_e2e_registry.py`、更新 2 篇 notes；CI workflow 与 models/README 仅根仓库；runner 无改动）及控制流诊断修复补同步（更新 importer/IR 测试/2 篇 notes）及验收口径校准与夹具隔离补同步（更新两篇 notes 与两个测试，记录追加至 diag 同步 note，无新增文件）及 P2 GEMM 探针补同步（S1i/AB0 新增 6 工具、更新 6 工具/4 notes、新增 5 篇 P2/guard 笔记；AB1a 新增 4 工具、更新 2 工具/4 notes、新增 2 篇笔记；AB1b 新增 4 工具、更新 2 工具/4 notes、新增 2 篇笔记；各新增 1 篇同步记录；AB2a 新增 4 工具、更新 2 工具/4 notes、新增 2 篇笔记；S1g 同步更新 5 篇 notes 与 1 篇同步记录、无工具改动；AB2b B box8 离线 blocker 文档补同步（新增 1 篇 notes、更新 3 篇 notes、无工具改动）；P2 loop8 E0 语义补齐补同步（新增 1 篇 notes、更新 3 篇 notes、新增 1 篇同步记录、无工具改动）；P2 TMA 字段解码复核+E1 纯 VMEM 三档真机/guard 登记补同步（新增 3 篇 notes、更新 6 篇 notes、新增 4 工具并更新 2 工具、新增 1 篇同步记录）；P4 ORT CPU 基线补同步（新增 2 工具、新增 2 篇 notes、更新 3 篇 notes、新增 1 篇同步记录，详见 `notes/xmnpu-p4-sdk-sync-20261224-ort.md`）；Round 13 验收口径校准补同步（无工具改动，更新 5 篇 notes、新增 1 篇同步记录，详见 `notes/xmnpu-p2-sdk-sync-20261224-reduce-calib.md`）；P1 Gather K>64 前端多段化主机补同步（新增 1 测试、更新 1 工具、新增 1 篇笔记与 3 篇更新笔记、新增 1 篇同步记录，详见 `notes/xmnpu-p2-sdk-sync-20261224-gather-k64.md`）；终版 240 tools/226 notes、全 SDK 1,341 文件 / 295,774,080 B（约 295.8 MB）（见 `sdk/xmnpu/CHANGELOG.md`、`notes/xmnpu-p4-sdk-sync-20261223.md`、`notes/xmnpu-p4-sdk-sync-20261224.md`、`notes/xmnpu-p4-sdk-sync-20261224-noncnn.md`、`notes/xmnpu-p4-sdk-sync-20261224-e2e23.md`、`notes/xmnpu-p4-sdk-sync-20261224-ci.md`、`notes/xmnpu-sdk-sync-20261224-diag.md`、`notes/xmnpu-p2-sdk-sync-20261224.md`、`notes/xmnpu-p2-sdk-sync-20261224-ab1a.md`、`notes/xmnpu-p2-sdk-sync-20261224-ab1b.md`、`notes/xmnpu-p2-sdk-sync-20261224-ab2a.md`、`notes/xmnpu-p2-sdk-sync-20261224-s1g.md`、`notes/xmnpu-p2-sdk-sync-20261224-ab2b.md`、`notes/xmnpu-p2-sdk-sync-20261224-e0.md`、`notes/xmnpu-p2-sdk-sync-20261224-e1.md`、`notes/xmnpu-p2-sdk-sync-20261224-reduce-calib.md`、`notes/xmnpu-p2-sdk-sync-20261224-gather-k64.md`）；已剔除厂商 `.so`、NBG、虚拟环境和大于 5 MB 的 npz/pkl 等中间数据。
- `notes/xmnpu-fsr402-manifest.md` 等记录了各模型/权重的来源与重排规则；较大的权重/测试数据需按笔记中的脚本从本地工作区或公开 AMD FidelityFX SDK 重新生成。

## 快速自检（主机，无需设备）

```bash
cd "小米Pad项目"   # 仓库根目录
python3 tools/xmnpu_conv_ops.py --check-tpl          # conv raw 模板校验（17/17）
python3 artifacts/xmnpu/qa/run_local_tests.py        # 本地 QA（26/26，约 40s）
python3 tools/xmnpu_compile.py models/prepared/mnist.onnx --precision f16   # CLI 烟雾（11 nodes）
tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py   # P4 非 CNN 5 模型 compile+interpret（52/52，主机；需本地模型与 ORT）
tools/mlvenv/bin/python tools/test_xmnpu_noncnn_device.py   # P4 真机门禁 mock（13/13，主机）
tools/mlvenv/bin/python tools/xmnpu_noncnn_device.py --dry-run  # 5 模型主机预检（不触 adb）
python3 tools/test_xmnpu_conv_graph.py --local-only  # 自研图编译器/内核本地对拍
python3 tools/test_xmnpu_onnx_conv.py --local-only   # ONNX 前端 Conv
python3 tools/test_xmnpu_exactconv.py --full         # 精确卷积内核本地仿真
python3 tools/test_xmnpu_fsr4_fp8.py                 # FSR4 FP8 严格链本地 14/14
```

真机验证需 root adb（`adb root` / KernelSU），并先持有设备锁；例如：

```bash
python3 tools/test_xmnpu_exactconv.py --verify
python3 tools/test_xmnpu_fsr402_full.py --verify     # 960x544 精确全链（耗时较长）
```

依赖：Python 3 + NumPy；部分 C++ 探针/运行时需主机 `g++` 与 Android NDK（不随仓，见 `notes/xmnpu-runner.md`）。设备测试脚本默认使用项目内记录的设备地址与 `/data/local/tmp/fsr4_npu` 工作目录，可按需通过参数/环境覆盖。

## 未随仓库分发的内容

- `rom/`：HyperOS 官方卡刷包与解包分区（约 36 GB，专有固件）。
- `nx/`、`out/`、`artifacts/`：GPU/NX 工具链、编译输出、全量测试产物/数据（约 8 GB）。
- `tools/` 下的 Android NDK、交叉编译工具链、venv、轮子与二进制（约 4.6 GB）。
- `sdk/npu/lib`、`sdk/npu/bin`、`sdk/npu/fsr412_lite`、`sdk/xmnpu` 中大于 5 MB 的模型/缓存数据（npz/pkl）与厂商闭源库。
- 设备专用二进制和从设备 `/data/local/tmp` 抓取的文件需通过笔记中的命令重建/推送。

## 合规与免责声明

- 本仓库仅用于兼容性研究、安全研究与自用设备上的逆向分析，**不包含**官方 OTA/固件、小米/玄戒厂商驱动与库、VeriSilicon 专有库、Arm 闭源组件或用户数据。
- FSR4 模型描述/权重文件与 HLSL/GLSL/WGSL 片段来源于公开的 AMD FidelityFX SDK 及本机驱动/程序的分析结果，仅作研究对照；相关商标与版权归其权利人所有。
- 本仓库未附开源许可证；在公开传播前请自行确认各地区法律、设备许可与第三方权利。逆向/真机执行有风险，作者不对设备损坏或数据丢失负责。

## 下载 / Releases

- [v0.1-fsr4-graphs](https://github.com/Orangeeeeeeeeee/xiaomi-pad9-pro-max-xmnpu/releases/tag/v0.1-fsr4-graphs)：玄戒 O3 NPU 的 **FSR4 4.0.2** 精确全链图计划（`fsr4-4.0.2-graphs.zip`，含 5 形状 `plan.xkg`/ELF/runner）与 **FSR4 Lite** xnnl 全图计划（`fsr4-lite-graphs.zip`，含 slim/高分辨率 `.xfg4`/运行时/权重）。
