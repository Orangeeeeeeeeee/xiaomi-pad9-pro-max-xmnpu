# xmnpu v1.0 验收证据归档清单与最小 tracked 建议（Q80）

> 基线 main `f0c8ac2`（R127）；只读离线审计，未触设备/未 push/未改 `.gitignore`·代码·验收，仅新增本笔记。关联：Q76 终审 `dcb88b9`、Q78 发布决策 `9b60043`(D7)、Q75 性能 `078f186`、Q77 文档同步 `86b7c18`、Q79 SDK `3561662`、Q33 发布包 `notes/xmnpu-v1-release-bundle-dry-run.md`。

## 1. 结论

- 设备/复跑/单窗证据现全在 gitignored 的 `artifacts/`（`.gitignore:5`），主工作区存在但干净检出不可得；tracked 侧仅 `models/reports/` 172 JSON（int8 逐位、robustness 40/40、1080p、ORT CPU、registry）。
- 推荐方案 A：track 小体积文本/JSON 摘要 + 统一 manifest（路径/SHA/命令/日期/boot_id/runner sha）；原始大体量（ELF/bin/npz/整 evidence 目录）不入 git，manifest 指向 ignored 路径并附复现命令。估算新增 ≤20 文件、约 0.17–0.42 MB，全文本无大二进制。
- 方案 B（全 ignored 仅受理 manifest+命令）体积最小但外部无法核验，发布证据链弱，不推荐单独采用。
- 引用一致性抽样 ~20 条（15 f16 双 SHA、Route A y.bin/payload、M8N `6a421aa8…`、W4a `66878cb4…`、5 个 AB2b 窗目录名/时间戳、robustness/1080p/models.json 计数、runner `6cccfb7a…`/boot_id `26dedf3e…`）全部与实际文件一致，未发现过期 SHA。
- 主要缺口：无同精度设备 A/B、无 ORT GPU/xnnl 基线（验收3 PARTIAL 根因）；QA runner 被 ignore 致干净检出不可复现（Q26 MISS）；Route A conv 证据与 flatten/batch 结果笔记仅在 ds 分支未入 main。

## 2. 证据锚点表（验收项 ↔ 路径 ↔ 规模 ↔ 状态 ↔ 建议）

| 验收项 | 原始路径（除注明均 ignored） | 文件数/字节 | 状态 | 建议 |
|---|---|---|---|---|
| 验收1 f16 15 模型 | `artifacts/xmnpu/qa/device_rerun_20261228/`（2 JSON，SHA 见笔记） | 2 / 372,386 | 已归档 ignored | track 摘要或全 JSON（+364 KB，需用户定） |
| 验收1 int8 2 模型 | `models/reports/int8_{mobilenetv2,shufflenetv2}_result.json` | 2 / 54,031 | tracked ✅ | 保持 |
| 验收2 Path C | `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/` | 27 / 158,715 | 已归档 ignored | track result/compare/manifest/sha（18 KB） |
| 验收2 AB2b 5 窗 | `artifacts/xmnpu/qa/ab2b_{b8,m8n,w2,w3,w4a}_evidence_*/result.json+sha256sums.txt` | 10 / 38,094 | 已归档 ignored | track result+sha（38 KB） |
| 验收3 性能 | `…/device_rerun_20261228/p4_device_bench_*.json`；`models/reports/p4_bench.json`、`ort_cpu_baseline.json` | — | bench ignored；reports tracked | 保持；A/B 缺口见 §5 |
| 验收4 e2e/registry/robustness | `models/reports/e2e_evidence_20261223/`、`models.json`、`p4_robustness.json` | 15 / ~400 KB | tracked ✅ | 保持 |
| Route A conv 单窗 | ds worktree `.worktrees/ds_dev_verify_gemm_conv/artifacts/xmnpu/dev_verify_gemm_conv/`（窗 20261228_211406） | 46 / 169,930 | 仅 ds 分支，主仓无 | 复制入主仓 ignored 后 track compare/manifest |
| flatten/batch 两窗 | `artifacts/xmnpu/dev_verify_gemm_flatten_batch/{batch,flatten_c32}/`（设备窗 063500/063600）；C64 仅主机 | 102 / 1.94 MB | 已归档 ignored；结果笔记在 ds 分支 | track host_summary×2+compare×2（~59 KB）；笔记待 R128 |
| QA 30 项 | `artifacts/xmnpu/qa/results.json`+`logs/` | 31 / 83,872 | ignored；runner ignored | track results.json（21 KB）；runner 入库需决策 |
| 候选A TMA 探针 | `artifacts/xmnpu/qa/tma_probe_a_evidence_20261228_202152/` | 8 / 25,470 | 已归档 ignored | 可选 track result+sha |

## 3. 最小 tracked 清单（方案 A 候选，估算）

- `models/reports/evidence_archive_20261229/manifest.json`（路径/SHA-256/字节/日期/boot_id `26dedf3e…`/runner `6cccfb7a…`/复现命令）≈8 KB。
- 15 f16 复跑：`device_rerun_summary.json`（从 256 KB 原 JSON 提取逐模型行）≈25 KB，或全量 372 KB（二选一）。
- AB2b 5 窗 result+sha ≈38 KB；gemm_oc 4 文件 ≈18 KB；flatten/batch host_summary×2+compare×2 ≈59 KB；QA results.json 21 KB。
- 合计 ≈20 文件 / 约 170 KB（不含复跑全 JSON）或 ≈420 KB（含）；均文本，无 ELF/bin/npz/权重。
- 工程建议（不实施）：以 `models/reports/evidence_archive_*/` 白名单目录承载，避免改 `.gitignore` 例外；`git archive` 发布包自动包含；manifest 注明 ignored 原始路径获取方式（ds worktree/主工作区路径+生成命令）。需附系统 release artifact：runner ELF 构建命令+SHA、QA/冒烟脚本（若入库）、NDK 版本说明（ignored，指向 README）。

## 4. 引用不一致/过期项（抽样 ~20 条，仅列差异，不实施修改）

| # | 位置 | 现象 | 建议 |
|---|---|---|---|
| 1 | Q 系列提示中 `notes/xmnpu-p4-device-run-20261228.md` | 实际为 `…-rerun-…`，无 "run" 版本 | 引用统一为 rerun |
| 2 | Route A conv 证据 | 仅存 ds worktree，主仓 `artifacts/` 无 `dev_verify_gemm_conv/` | 复制归档或 manifest 注明 ds 路径 |
| 3 | flatten/batch 设备结果笔记 | `notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify-result.md` 不在 main（ds `a74e462`/`6c5b403`） | 随 R128 集成 |
| 4 | `qa/results.json` 内嵌路径 | saved 路径指向 `.worktrees/ice_batch_r128/`（未改写，已知模式 toolchain-status:3324） | manifest 注明生成 worktree |
| 5 | `qa/device/device_summary.json` | 日期 2026-12-18（旧冒烟），非 12-28 复跑 | 勿作验收1 证据引用 |
| 6 | SDK 镜像 | 缺 `notes/xmnpu-p4-device-rerun-20261228.md`（Q33 §3） | SDK 同步时补齐 |

其余抽样（15 f16 双 SHA、Route A y.bin `cb417440…`/payload `f36e645d…`、M8N `6a421aa8…`、W4a `66878cb4…`、5 窗目录名/时间戳、robustness 40/40、1080p `20261222_141654`、models.json 23/22/1 与 15/15、runner/boot_id 计数）均一致。

## 5. 证据缺口（无法由仓库复现/尚无证据）

- 验收3 根因：无同精度整模型设备 A/B（优化 vs 基线）；无 ORT GPU 基线（`ort_cpu_baseline.json` 仅 CPUExecutionProvider）；无 xnnl 基线报告；异步/常驻 runner 未测；M2 70–80% 未达。
- 干净检出不可复现：QA runner `artifacts/xmnpu/qa/run_local_tests.py` 被 ignore（Q26 MISS）；`models/prepared/`、`rom/`、`nx/out/`、NDK 均 ignored，需按 README 重新获取。
- 未跑/未解：Route A C64 设备窗未执行（仅主机）；AB2b f00/f10 描述符语义未解码、C box>1 被阻、B 窗未解、W2 dispatch 行偏移语义未解、W4b K=8 未跑；M8N 仅设计未产线。区分：复跑/AB2b/gemm_oc/flatten-batch 属"已归档但 ignored"；A/B、GPU/xnnl 基线、C64 设备窗属"尚无证据"。

## 6. 扩展风险与待用户决策

- D7（Q78）：证据 JSON 入 tracked 需用户批准；本笔记仅为清单与建议，未实施任何入库/`.gitignore` 改动。
- 方案 A 风险：manifest SHA 随复跑会过期，须注明"快照日期+生成命令"；ignored 原始产物丢失后仅凭 manifest 不可完全复原（需设备重跑）。
- 方案 B 风险：外部无法核验 SHA/数值，发布证据链弱；若采用须附完整复现命令与设备/工具链版本。
- 待决策：① 复跑 JSON 全量 vs 摘要入 tracked；② QA runner/脚本是否入库；③ Route A conv 与 flatten/batch 笔记是否随 R128 一并集成；④ 发布包是否附 runner ELF 构建说明。