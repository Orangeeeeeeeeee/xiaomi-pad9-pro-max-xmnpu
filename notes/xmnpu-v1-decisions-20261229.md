# xmnpu v1.0 发布决策记录（用户 m06165，2026-12-29）

> 依据：用户 m06165 对 Q138 决策问题的回答；基线 main `4a1c3a4`（R152）；本记录不改变验收阈值/判定行（验收 1/2 PASS、3/4 PARTIAL、M2 未达、M3/M4 部分保持不变，除本表明确的效果）。

| ID | 用户决定 | 落地/效果 |
|---|---|---|
| D1 | 批准：AGENTS 统一 Path C，QA 26→30 | AGENTS.md:14/:79 浮点验收改为 roadmap §0 容差口径（默认 atol/rtol 0.02/0.02；mobilenetv2 0.05；candy/mosaic 0.6 特例；严格 ≤2 ULP 仅诊断参考）；不改阈值。 |
| D2 | 批准：QA 26→30 | AGENTS.md:48/:49/:115 与 roadmap:63 QA 26/26→30/30；release-notes:134 与 README:374 已修；QA runner 仍 gitignored（保持 ignored + 复现命令文档化，不破 artifacts 边界）。 |
| D3 | 批准单窗 A/B（同设备同精度、固定模型/频点） | v1-perf 单窗获准（lead GO+安全门；Q139 runbook→ds 执行）；验收 3 仍待结果，不预写 PASS；手写 FSR4 同图同精度基线仍不可得。 |
| D4 | 接受 PARTIAL 草案，M2 延后 v1.x | v1.0 以草案+明确限制发布口径推进；验收 3/4 PARTIAL、M2 未达、M3/M4 部分如实声明；不写发布就绪/已批准。 |
| D5 | M2 延后 v1.x | P2 通用内核代码生成（GEMM/Transpose/通用 Conv/性能 70–80%）列入 v1.x；v1.0 发布说明标注 M2 未达；v1.x 计划已含广义 AB2（m06044）。 |
| D6 | lead 决定：保持 R1c opt-in，默认推荐 R2 | 默认行为不变；计时需显式 `--runner`；发布说明注明。 |
| D7 | 提交小体积报告 JSON，其余保持 ignored | 仅将选定小体积报告 JSON 提交 `models/reports/`；大二进制/gitignored artifacts 不随仓；发布说明注明复现环境；后续批次执行。 |
| D8 | 已由用户 m06037 解决 | 固定 M8N（M=8,K=8,N=512 f32、C box1/B box8、opt-in）纳入 v1.0；C box2/f10/窗口上限/通用 GEMM 仍 [未证/非阻断]，列入 v1.x；不宣称通用 GEMM/M2 达成。 |
| D9 | Z 支持 = 清晰诊断/错误处理，并入验收 4，不单列 | 发布说明/验收说明不再出现未定义“Z 支持”；验收 4 仍 PARTIAL（覆盖子集内 PASS），按既有诊断/健壮性口径表述；不新增功能项。 |

## 进行中/后续
- D3：Q139 生成单窗 runbook；lead 复核后交 ds 执行；证据（含小结果 JSON）按 D7 归档；若结果不足以证性能不退化，验收 3 继续 PARTIAL。
- D2：runner 复现性保持“ignored + 文档化命令”（用户未选入库方案）；Q73 方案保留为后续。
- D5：v1.x 计划（广义 AB2 + M2 + Path A）；不阻断 v1.0。
- push/最终发布：仍需用户明确授权；当前仅本地提交。
