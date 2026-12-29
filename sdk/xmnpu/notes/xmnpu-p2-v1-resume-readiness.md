# Q137 — v1.0 恢复就绪度审计（AB2b 固定 M8N 后，主机只读）
> 2026-12-29；本地 Qwen 子代理；worktree qwen/v1-resume-readiness @9803053（main=R150/Q136 后）。未触设备/adb/NPU、未改现有代码/工具/guard/plan/阈值/文档/SDK、未 push；仅新增本笔记。依据：main 9803053 README/acceptance/release-notes/roadmap/AGENTS/final-report/toolchain/ledger、Q101 e29707e、Q78 9b60043（=main a761d0f 同）、Q136 e1b1881。
## 1. Q101 发现复核
- 仍成立：release-notes:134"本地 QA 26 项（~36s）"（中，可即改，不依赖 D1–D9）；acceptance:3 头部"R130 文档同步中 hash 待定"（低，现更陈旧——R150 已入 main）；AGENTS:14/:78 ULP≤1–2 ULP（D1 待用户）；AGENTS:47/:48/:114 + roadmap:63 QA 26（D2 待用户）；final-report:424/:437 QA26/26 无历史标注、:428 274MB 主仓口径（低）。
- 已修：sdk/xmnpu/README.md:1 头部已更新 R149/R150（但新增陈旧：:1/:17/:22"R150/R149 待 ff"——二者均已入 main）；toolchain:3535"互斥/API 同拒"已修正为"CLI 互斥拒绝（API 层互斥未单列；低风险非阻断，Q136）"。
- 新增不一致（R151 需修）：README:374"QA 26/26"与 README 自身 QA 节"当前 30/30"矛盾；README:357"notes 397 md/400 文件（R100 实测）"vs 当前 604/607；ledger 尾部"最后更新 R136"陈旧（其后已有 §10.6–10.8/Q136）；acceptance/release-notes/final-report 均无 R137–R150 条目（最新事实注 R136/R136/R132）——Q136 结论未反映到验收/发布文档。
## 2. Q136 落地复核（9803053 一致）
toolchain §R149(:3532)+Q136 行(:3537)、ledger §10.8(:406)+Q136(:413) 与 Q136 笔记一致；SDK 镜像 Q136 笔记 root↔SDK 字节同；SDK tools xmnpu_compile/probe_m8n/m8n_production 全同；无"API 同拒"残留为当前声明（toolchain:3536"未合 main"为历史批次态，可接受）。缺口：README 无 R149/R150 专条（惯例允许），但 QA 计数/notes 计数陈旧。
## 3. 最小待办与顺序（不实际改）
- 可立即执行（无需用户新指令，仅文档/台账）：①release-notes:134 QA26→30；②acceptance:3 + sdk README:1 头部→R150/9803053 基线；③final-report:424/:437 历史标注；④README:374 QA26→30 + notes 计数校准；⑤ledger 尾部更新；⑥AB2b 任务树收口（probe1 完成关闭/probe2 暂停/probe3 关闭/C box2·f10·窗口上限·通用 GEMM 标注未证非阻断，Q136 §3）；⑦R151 文档批：acceptance/release-notes 补 R137–R150 + Q136 结论 + AB2b 未证项标注。验收：git diff --check + doc_counts + root↔SDK cmp。
- 必须等用户：D1（AGENTS ULP，硬约束）；D2 部分（AGENTS:47/48/114 + roadmap:63）；D3（验收 3 设备 A/B=v1-perf，需设备窗+用户批准+lead GO）；D4（PARTIAL 发布口径/M2 未达/验收 3/4 措辞）；D5（M2 延后，lead 荐延后）；D7（证据归档/.gitignore）；D8 更新（接受固定 M8N 口径+C box2/通用 GEMM 延后非阻断——Q136 前置；M8N 已 R149 实现但设备生产 runner 未实跑）；D9（Z 支持澄清）；GitHub push（本地 main 领先 remote 84eeb03，需重新授权）。
- lead 可裁决：D6（R1c 保持 opt-in，零风险）；D2 非 AGENTS 文档同步；AB2b 任务树收口；R151 批集成（iceman/beam）。
## 4. 恢复执行建议（给 lead）
1. R151 文档批（①–⑤+AB2b 未证项标注）先行，无设备/无用户依赖，可排期。
2. D1–D9+D8 更新打包提交用户裁决；裁决前发布措辞用 Q78 §5"草案+明确限制"，不写达标/发布就绪。
3. v1-perf 仅在用户批准 D3 后开设备窗（lead GO+.devlock+固定频点+先精度后计时）；不重开 C box2 盲探/不重试 probe2。
4. 用户裁决后集成批：AGENTS/roadmap（D1/D2）+release-notes 定稿+SDK 同步+（若批准）证据归档/push。
5. M8N 设备生产 runner CLI out_dir 实跑为可选非阻断（单窗+持锁+批准），非恢复前置（证据已 SHA 迁移）。
Blocker：D1–D9/D8 更新待用户；v1-perf 设备窗待批；push 待批。无其他硬 blocker。