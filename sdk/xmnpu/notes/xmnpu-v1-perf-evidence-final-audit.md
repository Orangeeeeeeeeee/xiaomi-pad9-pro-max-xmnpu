# Q75 验收 3「同精度设备性能 A/B」证据最终审计

- 基线 main `f0c8ac2`（R127）；分支 `qwen/v1-perf-evidence-final-audit`；主机离线只读，未触设备/未 push。
- 审计对象：验收 3（roadmap §0:18「性能：相对当前手写 FSR4 链无系统性退化」；acceptance §0:625 / §1.3:714）。日期 2026-12-29；仅新增本笔记，不改验收/AGENTS/roadmap/代码。

## 1. 结论

**验收 3 仍 PARTIAL，现有任何证据均不足以改判。** 受控同精度设备 A/B（对照手写 FSR4 链）从未执行；
两篇 perf-ab 窗为协议验证（mnist base-vs-base 无优化变量；googlenet tileir off/on 差异在噪声内、覆盖仅 1.08–1.57% 节点、未控频、单窗）；其余设备单窗均为正确性证据非性能 A/B；外部 FSR4/ORT/xnnl 数非同图同精度。

## 2. 证据表（a 主机仿真 / b 设备正确性单窗 / c 受控同精度 A/B / d 外部参照）

| 类别 | 证据 | 出处 | 模型/形状 | arms | runs | 频率/环境 | 关键值 | 判定/限制 |
|---|---|---|---|---|---|---|---|---|
| a | p4_bench 快照 | models/reports/p4_bench.json | 15 模型 f16 | 单臂 | — | 主机+设备混合快照 | plan 88,092,436 B / nodes 147,889；gen 2026-12-21 | 非受控 A/B，仅基线快照 |
| a | ORT CPU 基线 | models/reports/ort_cpu_baseline.json | 23 模型 f32 | 单臂 | warmup2/iter5 | 主机 CPU 单线程 | 23/23 ok；2 量化仅 golden 诊断 | f32 vs 设备 f16 不可直接比，仅诊断 |
| a | 单 kernel 探针 | notes/xmnpu-p2-e2e.md | 单 kernel | 生成 vs 手写 | — | 主机 | 0.82ms vs 0.91ms≈0.90× | 探针证据，非 Gate M2 |
| b | Route A OC GEMM 单窗 | R125 artifacts/.../gemm_oc_dev_verify_20261229_070000 | M=4,K=256,N=128 f16 | 单臂 | 1 | 真机单窗 | Path C limit 0.086696；strict ULP max=64 | 正确性，非性能；ULP 不达 ≤1–2 |
| b | flatten/batch | R126/R127 工具+笔记 | OC>64 flatten/batch | 单臂 | 主机 | 主机 interpret | 36/36、23/23 | 真机执行未验证，不宣称 device proven |
| b | Route A flatten/batch 单窗 | R128 `ice/batch-r128`（未并 main） | flatten C32/batch | 单臂 | 1 | 真机单窗 | Q71 复核 PASS | 正确性单窗，非性能 A/B |
| b | AB2b M8N/W3/W4a | R118–R121 | 探针 | 单臂 | 1 | 真机单窗 | bit-exact/逐位 | 正确性探针，非性能 |
| b | FSR4 1080p 全链 | notes/xmnpu-fsr402-full-chain.md §11 | 1080p 62 段 | 单臂 | 1 | 真机 | device 167.9s、inst 25,082.5ms、launch 10,991.1ms、14/14 逐位 | elapsed 仅记录，非对照手写链的受控 A/B |
| c | mnist base-vs-base | ds `25faa5b` / notes/xmnpu-v1-perf-ab-mnist.md | mnist f16 | base vs base（同配置） | 4 | ambient 未控频 | total 38.963→36.902ms（−5.29%）单次噪声 | 协议验证，无优化变量，verdict not_evaluated |
| c | googlenet tileir off/on | ds `87b7144` / notes/xmnpu-v1-perf-ab-googlenet.md | googlenet f16 | off vs on | 8（timed n=3 对） | ambient 未控频 | 中位 total off 4658.4 vs on 4705.6ms（+1.01%），范围重叠 | 最接近受控 A/B，但噪声内/低覆盖/单窗，不构成退化/提升或 PASS |
| c | Q22 协议设计稿 | `83c9905` / notes/xmnpu-v1-perf-ab-protocol.md | — | A/B/C 方案 | — | — | 设计稿未执行 | 待裁决口径 |
| d | 手写 FSR4 XFG4 | notes/o3-npu-perf-v4.md | 540x960 31 ops int8 | 频率 A/B | 多次 | 1530/440MHz | 1530 CU4P2 21.4–21.8ms；440 ambient 34.1–35.1ms | 不同图/精度/测量边界（仅 launch+sync），非同一对象 |
| d | FSR4 4.1.2 Lite | notes/fsr412-lite-perf.md | 540x960 int8 | 优化前后 | 多次 | 真机 | NPU ~57.7ms（优化） | 不同图/精度，外部参照 |
| d | xnnl 全图 | docs/final-report.md §13 | 全图 | CU/PERF 档 | 多次 | 1530MHz | exact 18.9–20.0ms、fast 14.3–14.7ms | 不同对象，外部参照 |
| d | ORT GPU / xnnl 基线 | — | — | — | — | — | 缺失 | gap（evidence-matrix §5） |

## 3. 数字与来源一致性

抽查一致：googlenet/mnist 笔记数字与证据 JSON 相符（Q38 已核）；p4_bench plan/nodes 与发布矩阵一致（88,092,436 / 147,889）；
ORT 23/23、providers 仅 CPU。无发现数字造假或来源错配。mnist 第一窗 1 次失败 run（旧默认 runner 不支持 `--timing`，根因已定位，第二窗通过），非无效设备 run。

## 4. 缺口与最小剩余取证计划（验收 3 仍 PARTIAL）

缺：同精度设备受控 A/B（对照手写 FSR4 链）、ORT GPU/xnnl 基线、异步流水/常驻 runner、Gate M2 生成内核 ≥70–80%。
最小步骤（需 lead/用户授权，参照 Q22 §2 与 Q38）：
1. 裁决性能基线口径（A 同设备同精度 A/B 主门禁 / B 手写诊断 / C ORT·xnnl 诊断）与频点策略。
2. 受控同精度设备 A/B 窗口：同模型同精度、明确优化变量（tileir on/off、memplan on/off、R2 reuse-stream）、固定频点（临时可回退）、N≥3–5 对、warmup 排除、先校验 hash/精度后计时；需真机窗口 + `.devlock` + lead GO。
3. 手写 FSR4 链同图同精度基线（方案 B）或明确降级为图级目标口径并获确认。
4. ORT GPU/xnnl 基线（诊断，不得相除算加速比）。
5. R1c timing runner 默认化裁决；证据归档裁决（ignored artifacts 是否提交）。
6. 明确验收 3 口径是否含 Gate M2 与常驻/异步流水。
**不足以改判的历史数据**：mnist base-vs-base（无优化变量）、googlenet off/on（噪声/低覆盖/单窗/未控频）、全部正确性单窗、外部 FSR4（非同图同精度）。

## 5. 文档口径建议（仅建议，不修改）

acceptance §0 / 发布草稿 §3 矩阵 / README:79 / final-report 补注对验收 3 表述一致（均 PARTIAL、仅协议验证、非 PASS），未发现过强措辞。
memplan 口径冲突（§0 4.11× vs §1.3 快照 1.67×）已由发布矩阵注明「以 §0 为准」，一致。
AGENTS.md:14/:78 ULP 措辞未同步 Path C 属验收 2 范畴，非验收 3。
**R128 说明**：`ice/batch-r128` 当前未改 acceptance/roadmap/README/release-notes/toolchain-status（diff 为空），仅新增 Q70–Q73 笔记与 guard/QA 硬化；本审计基于 main `f0c8ac2`，若 R128 后续更新文档需复核。

## 6. 风险/依赖

- 设备窗口需用户批准 + lead GO；频点 hold 需 root 且可回退（/dev/npu_freq_qos_min）。
- 证据在 ignored artifacts（artifacts/xmnpu/perf_ab_*），不随仓分发。
- R1c timing runner 为历史二进制（非默认），需显式 `--runner`。
- p4_queue 仍不透传 `--runner-*`（tools/xmnpu_p4_queue.py:889/:947）。