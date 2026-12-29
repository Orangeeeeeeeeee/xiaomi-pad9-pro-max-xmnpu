# xmnpu v1.0 验收 1/2/4 与 Gates M0–M4 最终证据审计（Q76）

> 基线 main `f0c8ac2`（R127，2026-12-29 07:07）+ 分支清单；主机离线只读，未触设备/未改已有文件/未 push。
> 验收 3 细节见 Q75 `notes/xmnpu-v1-perf-evidence-final-audit.md`（`qwen/v1-perf-evidence-final-audit`@`078f186`，未入 main），本笔记不重复，仅引用其结论。

## 结论摘要
- 验收 1 **PASS**（17=15 f16+2 int8 真机通过；严格 ULP 诊断 Fail 不阻断，Path C 口径）
- 验收 2 **PASS（Path C）**；AGENTS.md:14/:78 旧措辞冲突待用户授权
- 验收 4 **PARTIAL（覆盖子集内 PASS）**
- Gate：M0 PASS、M1 PASS 5/5、M2 未达、M3 部分、M4 项1 PASS 其余 PARTIAL
- **v1.0 发布判断：不能写「已达成/发布就绪」**；只能以草案/PARTIAL+限制声明发布，待用户裁决

## 验收 1/2/4 对照
| 项 | 判定 | 证据（file:line / commit / JSON） | 与文档一致性 |
|---|---|---|---|
| 验收1 ≥15真机 | PASS | 15 f16 2026-12-28 复跑 15/15 fail=0（`notes/xmnpu-p4-device-rerun-20261228.md`；基线 260e716/证据 ba8f929/16:20:04–16:30:22）；2 int8 diff=0（`models/reports/e2e_evidence_20261223/int8_*_result.json`，tracked）；registry 23=15+2+5+1、device_pass 22=17+5（`models/models.json` e2e_summary）；tinyyolov3 非目标 local fail；synthetic 5 不计（v1_f16_targets 15/15） | 一致；复跑 JSON 在 artifacts/（gitignored）不可分发=已知缺口 |
| 验收1 int8逐位 | PASS | diff=0/max_abs=0（int8_mobilenetv2/shufflenetv2_result.json，2026-12-23） | 一致 |
| 验收1 浮点容差 | PASS(Path C) | atol/rtol 0.02/0.02（mobilenetv2 0.05、candy/mosaic 0.6 特例）；严格≤2 ULP 全量 Fail 仅诊断 | 一致；无文档把 Path C 写成严格 ULP PASS |
| 验收2 精度约定 | PASS(Path C) | 裁定：用户 m27439 授权 lead；roadmap §0:17、acceptance §0:4、`notes/xmnpu-p4-ulp-fix.md` §0；strict ULP 当前 Fail | **冲突**：AGENTS.md:14/:78 仍写「浮点≤1–2 ULP」未同步 Path C（Q70/Q74 P1-1，待用户授权，本审计不改） |
| 验收4 健壮性 | PASS(子集) | robustness 40/40（`models/reports/p4_robustness.json` cases_total=40/passed=40/failed=0；25 定向负例+15 fuzz，seed 0x584D4E5055，`tools/test_xmnpu_robustness.py:319/:360`）；E_* 结构化诊断+CLI 非零 rc 无 traceback | 一致 |
| 验收4 模型库 | PARTIAL | e2e 29/29（完整 e2e 套件条件运行）、registry 5/5（5 非 CNN device PASS）；QA 30/30（runner 30 项/results.json 30 tests 0 fails，R127 后 07:26；runner gitignored） | **缺口**：文档仍写 QA 26（AGENTS:47/48/112、roadmap:63、release-notes:98/111/123/251、README 多处）=26→30 待 R129/用户；「Z 支持」仓内未找到对应内容（需 lead 澄清） |

## Gate 对照
| Gate | 状态 | 证据/缺口 |
|---|---|---|
| M0 | PASS | FSR4 回归不退化+CLI 加载 3 模型+ISA 缺口表（acceptance §2 P0 全 PASS） |
| M1 | PASS 5/5 | `models/models.json` m1_gate passed=True 5 模型 device PASS；2026-12-28 复跑五模型全 PASS |
| M2 | 未达 | GEMM/Transpose/通用 Conv 生成 MISSING；探针 0.82 vs 0.91≈0.90× 非门禁；TMA-in-loop FAIL 冻结；Route A conv 路径/M8N 探针是事实/模板非通用生成器；性能 70–80% 未证 |
| M3 | 部分 | memplan 4.11×≥2× 达成（`notes/xmnpu-toolchain-status.md:540/:548`，6093.2→1482.3MB）；1080p 62 段 14/14 真机 PASS（`models/reports/p3_fsr4_1080p_device_3.json` run_ts 20261222_141654，auto_split 无手工 split，14 passes size_ok/tail_zero，element/bytes_mismatch=0）；§1.3 快照 1.67×<2× 口径冲突以 §0 为准；regions 5.03× 真机 FAIL 默认关不计；常驻 runner 未做 |
| M4 | 部分 | 项1（≥15 真机）PASS；项2/3/4（性能基准/健壮性诊断/打包 SDK CI）PARTIAL |

## 跨文档冲突/缺口
1. **AGENTS.md:14/:78**「浮点≤1–2 ULP」vs roadmap §0/acceptance §0 Path C（2e-2 atol/rtol）——最严重不一致，待用户授权统一（Q70/Q74 P1-1）。
2. **QA 计数 26→30**：runner 30 项全过，文档（AGENTS/roadmap/release-notes/README）仍写 26；待 R129/用户。
3. **acceptance §0 事实注**止于 R116（:17），缺 R117–R128；顺序乱（:15 R114、:17 R116、:19 R115、:21 R113）。
4. **final-report.md** 事实补注缺 R117，R127 插在 R126 前（:15/:17）顺序乱；R122–R127 注仍写「待 ff main」但 f0c8ac2 已是 main（过期）。
5. **memplan 口径**：acceptance §0 4.11× vs §1.3 快照 1.67×——发布矩阵已注明以 §0 为准（一致）。
6. **验收 3**：release-notes/acceptance/README 均 PARTIAL，与 Q75 结论一致，无过强措辞。
7. **SDK README**：`sdk/xmnpu/README.md` 已同步 R127（:6）；顶层 `sdk/README.md` 为 FSR4 SDK 文档不含 xmnpu 轮次（预期）。
8. **历史保留**：README/acceptance 保留历史快照+过期标注（一致）。

## 证据缺口/ignored 归档
- 12-28 复跑 JSON（p4_device_20261228_162004.json + bench）在 artifacts/（gitignored）不可分发；笔记 tracked。
- QA runner（`artifacts/xmnpu/qa/run_local_tests.py`）gitignored，干净检出不可复现（Q26 MISS）；Q28 `tools/xmnpu_qa_repro.py` 只读预检 11 项夹具依赖。
- models/prepared/、rom/、nx/out/、NDK 均 gitignored；复现需按 README 重新获取。
- 候选 A/AB2b-B8/M8N/W2/W3/W4a 设备证据在 artifacts/（gitignored）。
- 「Z 支持」仓内未找到对应内容（需 lead 澄清是否指诊断清晰性或其他）。

## 最小补证/清理建议（不实施，待裁决）
1. 用户授权后统一 AGENTS.md:14/:78 为 Path C 措辞（Q70/Q74 最小补丁草案）。
2. R129/用户校准 QA 计数 26→30（AGENTS/roadmap/release-notes/README）。
3. 补 acceptance §0 事实注 R117–R128（含 R127 集成、R128 进行中状态）。
4. 修正 final-report 事实注顺序/缺 R117/「待 ff main」过期表述。
5. 裁决是否将 12-28 复跑 JSON/QA runner 归档入 git（可分发性）。
6. 验收 3 若需改判，按 Q75 §6 六步取证（需用户批准设备窗+lead GO）。

## 用户决策清单（必须用户/lead 裁决，不代替决定）
1. AGENTS.md:14/:78 ULP 措辞是否统一为 Path C（v1.0 前必须）。
2. 验收 3 性能口径：是否执行同精度设备 A/B（Q22 协议）/手写 FSR4 同图基线。
3. 是否接受 PARTIAL 状态发布 v1.0（release-notes §6 项3）。
4. QA runner 是否入 git/26→30 计数校准（Q73 方案）。
5. M2 是否纳入 v1.0 范围或延后 v1.x。
6. R1c runner 是否改默认（当前 opt-in，默认推荐 R2）。
7. 证据归档/可分发：12-28 复跑 JSON/候选 A/AB2b 证据是否入 git。
8. Gate 判定保守口径：v1.0 发布声明是否明确「M2 未达/M3 部分/验收 3/4 PARTIAL/严格 ULP Fail 诊断」。

**保守建议（如不裁决）**：v1.0 仅可以「草案/PARTIAL+明确限制声明」发布（验收 1/2 PASS、验收 3/4 PARTIAL、M2 未达、M3 部分、严格 ULP 诊断 Fail、证据分发缺口）；**不得写「v1.0 已达成/发布就绪/M2 达成/device proven」**。最终发布判断权在用户/lead。