# xmnpu v1.0 文档一致性审计笔记（Q26，只读）

> 日期：2026-12-28。性质：只读文档一致性审计——未修改任何既有文件、未触设备（无 adb/su/NPU/推送/设备锁）、未联网、未 push、未 checkout 其他分支。
> 工作区：worktree `.worktrees/qwen_docs_audit`，分支 `qwen/v1-docs-consistency-audit`，基于 main `532a825`（Round 109）。
> 分支文档原文经 `git show <ref>:<path>` 读取（未 checkout）；导出副本置于 worktree 内 `.tmp_q26_audit/`，用后已清理。

## 1. 范围与方法

审计对象（main `532a825` 工作树）：`README.md`、`notes/xmnpu-general-compiler-roadmap.md`、`notes/xmnpu-toolchain-status.md`（重点 §16 与头部口径）、`docs/final-report.md`、`AGENTS.md` §1/§3/§5。
未合入分支文档（`git show` 读取）：Q24 发布说明草案 `qwen/v1-release-notes:docs/xmnpu-v1.0-release-notes-draft.md`（`bc06e24`）、Q20 证据矩阵 `qwen/v1-release-matrix:notes/xmnpu-v1-release-matrix.md`（`c9c55c7`）、Q21 设备审计 `qwen/device-verify-audit:notes/xmnpu-host-only-device-verify-audit.md`（`ab50f39`）、Q22 性能协议 `qwen/v1-perf-protocol:notes/xmnpu-v1-perf-ab-protocol.md`（`83c9905`）。
方法：逐节比对验收口径/计数/Gate 状态；对文档抽取的关键路径做 `test -e`、对分支/提交做 `git rev-parse --verify`/`git cat-file -e`（不逐条抄全量 400+ 文件）；运行 `tools/xmnpu_doc_counts.py --json` 核对实际计数。只报告可复现的具体冲突。

## 2. 结论摘要

- **发布前必须修正（2 项）**：① `AGENTS.md` §1/§5 浮点精度仍写「≤1–2 ULP」，与权威验收口径（roadmap §0 / Path C 裁定）冲突；② `docs/final-report.md` 无醒目历史标注，且 §16/§17 以当前口吻陈述已被 v1.0 取代的状态与过期计数。
- **可随发布注明（7 项）**：QA 26/26 依赖 gitignore 的 `artifacts/`（干净检出不可复现）；Q20 的 `m1_*.json` 计数错误；验收顶部 Round 109 注计数与 R109 同步笔记/实测漂移；R109 字节数与实测差 29 B；路线图 `sdk/xmnpu 274MB` 旧值；Q21 基线过期（maxmin/softmax 已由 R109 集成）。
- **纯历史说明（无需改）**：验收 §1–§5 旧数字（1.67×/guard 157/preflight 47/注册表 18）已被文内 :8–9 显式标注为历史快照；toolchain-status §16（2026-12-18 终稿）为历史基线，已被 §17–§163 与验收 §0 覆盖。
- 总体：验收 1–4 状态、Gate M0–M4、模型计数口径（15 f16 + 2 int8 + 5 合成 + tinyyolov3）在 README/路线图/状态/Q24/Q20/验收间**一致**；主要缺口集中在 `AGENTS.md` 精度措辞与 `final-report.md` 历史标注两处。

## 3. 问题清单（编号 · 严重度 · 位置 · 证据 · 建议）

**P1［高·发布前必须修正］AGENTS.md 浮点精度与 Path C 验收口径冲突**
- 位置：`AGENTS.md:14`（验收口径行）、`AGENTS.md:78`（精度约定行）。
- 现状：两处均写「浮点 ≤1–2 ULP」/「f16 目标 ≤1–2 ULP」。
- 证据：权威口径 `notes/xmnpu-general-compiler-roadmap.md:17` 已改为「浮点路线在声明的 atol/rtol 容差内（默认 0.02/0.02；mobilenetv2 0.05、candy/mosaic 0.6 特例）；严格 ≤2 ULP 作为诊断指标保留（当前全量 strict Fail；Path A 列 v1.x，不阻断 v1.0——2026-12-28 Path C 裁定，见 `notes/xmnpu-p4-ulp-fix.md` §0）」。`AGENTS.md` 最后更新 2026-12-21，早于该裁定。Q24 草案 :42 与 §6.4 已自行标注此冲突（「AGENTS.md §1 仍写'浮点 ≤1–2 ULP'未同步 Path C」）。
- 建议：`AGENTS.md:14` 改为「浮点模型级门禁采用声明 atol/rtol（默认 0.02/0.02；mobilenetv2 0.05、candy/mosaic 0.6 特例）；严格 ≤2 ULP 为诊断指标」；`AGENTS.md:78` 同步。属改文件操作，需授权（本审计只读未改）。

**P2［中·发布前必须修正］final-report.md 无历史标注且 §16/§17 状态过期**
- 位置：`docs/final-report.md:3`（仅 NPU_OUT_BASE 更正注）、`:383` §16 头、`:388`、`:394` §17 头、`:396`、`:401`、`:403`。
- 现状：头部日期 2026-12-16，但正文追加至 §17（2026-12-21—22）；全篇无「已被 v1.0 取代/历史快照」醒目历史标注，§11/§17 以「本轮更新/已达成」当前口吻叙述。
- 证据（过期计数，均可 grep 复现）：`:396`「18 个真实 ONNX 模型库（15 f16 + 2 int8 + tinyyolov3 非目标）」——当前注册表为 23 模型（15 f16 + 2 int8 + 5 synthetic + 1 local fail）；`:403`「guard 166/166、preflight 53/53」——当前为 guard 209/209、preflight 65/65（README :21/:208）；`:401`「memplan …1.67×；目标 ≥2× 未达」——当前默认 memplan 4.11×（README :209、验收 §0、toolchain-status §24 :540/:548）；`:388`「1920x1080 仅离线 compile-only…未真机」与同文件 §17「1080p 真机 14/14」自相矛盾（§16 旧、§17 新）。
- 建议：在 `docs/final-report.md` 头部加显著历史标注，如「本报告为 2026-12-16 阶段快照，§13–§17 截至 2026-12-22；当前能力与验收以 `notes/xmnpu-v1-acceptance.md` §0 与 `README.md` Round 109 节为准」；或移入 `docs/archive/`。

**P3［中·可随发布注明］QA 26/26 依赖 gitignore 的 artifacts/，干净检出不可复现**
- 位置：`.gitignore:5`（`artifacts/`）；引用方 `README.md:21/:29`、`notes/xmnpu-v1-acceptance.md:14`、Q21 :62、Q24 §3/§4。
- 现状：`artifacts/xmnpu/qa/run_local_tests.py` 在干净 worktree 中不存在（实测 `test -e` MISS；主仓存在）。所有「QA 26/26」声明依赖该 gitignore 路径。
- 证据：Q21 :62 记「QA 26/26（首跑 25/26 缺夹具 `fsr4_real_capture/r1080`，补只读链接后 26/26）」；Q24 §4 限制 11 已注明 `artifacts/` gitignore。
- 建议：发布说明注明「QA 26/26 需主工作区 `artifacts/` 夹具」，或提交夹具清单/最小复现脚本，使 26/26 可从仓库独立复核。

**P4［中·可随发布注明］Q20 证据矩阵 m1_*.json 计数错误**
- 位置：Q20（`git show c9c55c7:notes/xmnpu-v1-release-matrix.md`）:98。
- 现状：「`models/reports/m1_*.json`（16 个，含 tinyyolov3 非目标）」。
- 证据：实测 `m1_*.json` 共 **93** 个（`git ls-tree -r --name-only c9c55c7/532a825 -- models/reports/ | grep -c 'm1_.*\.json'` = 93，与磁盘一致）；非 history 主报告 **18** 个（15 f16 + 2 int8 + tinyyolov3）。「16」与任何一致口径不符（仅 15 f16 + tinyyolov3 = 16 勉强吻合但漏 2 个 int8）。
- 建议：Q20 :98 改为「18 个主报告（15 f16 + 2 int8 + tinyyolov3 非目标），另 75 个 history/evidence 变体」。

**P5［低·可随发布注明］验收顶部 Round 109 注计数与 R109 同步笔记/实测漂移**
- 位置：`notes/xmnpu-v1-acceptance.md:14`（Round 109 注）vs `notes/xmnpu-p3-sdk-sync-20261228-r109.md:72-73`（§5）。
- 现状：验收 :14 记「根 notes 417 / 顶层 420 文件、sdk tracked 880 files（同步后）」；R109 同步笔记 :72 记「notes_md=418、notes_top_level_files=421、sdk tracked=881」。
- 证据：worktree 实测（`tools/xmnpu_doc_counts.py --json`，532a825）= tools 319 / notes_md 418 / 顶层 421 / sdk tracked 881，与 R109 同步笔记一致，验收 :14 各低 1。
- 建议：校准 `notes/xmnpu-v1-acceptance.md:14` 计数至 418/421/881。

**P6［低·可随发布注明］R109 同步笔记 sdk 字节数与实测差 29 B**
- 位置：`notes/xmnpu-p3-sdk-sync-20261228-r109.md:72`。
- 现状：声明 `sdk_xmnpu.tracked.file_bytes=22017791`、`du_bytes=22061459`。
- 证据：worktree 实测（532a825）`file_bytes=22017762`、`du_bytes=22061430`（各差 29 B）；计数（881/319/418/421）完全一致。
- 建议：注明字节差为测量时点/夹具差异，或复测校准（不影响计数结论）。

**P7［低·可随发布注明］路线图 sdk/xmnpu 体积旧值**
- 位置：`notes/xmnpu-general-compiler-roadmap.md:113`「`sdk/xmnpu` 已 274MB」；对照 `AGENTS.md` §5 体积控制目标 274MB、Q24 §2 实测主工作区 du 290M / 300,298,412 B（R108 计数校准 `e060a1b`）。
- 现状：路线图 274MB 为 2026-12-18 旧值，已被 Q24 实测取代。
- 建议：路线图更新为实测值或注明「目标 274MB，当前约 290M」。

**P8［低·信息］Q21 设备审计基线过期（maxmin/softmax 已由 R109 集成）**
- 位置：Q21（`git show ab50f39:notes/xmnpu-host-only-device-verify-audit.md`）:4 基线 main `243a8f7`、§0 表。
- 现状：Q21 §0 表将 `qwen/maxmin-ncl1d@9b79ceb`、`qwen/softmax-ncl-axis2@4ca4125` 列为「待集成/需用户授权」。
- 证据：R109（main `532a825`）已 cherry-pick 集成二者（`a0135b8`/`748711b`，README :25、验收 :14）；Q24 §7 已正确区分「R110 待集成」与「R109 已集成」。Q20/Q22 基线同为 `243a8f7`（:4）。
- 建议：发布以 Q24 §7 为准；Q21 注明「基线 243a8f7，maxmin/softmax 已由 R109 集成」。Q20/Q21/Q22 结论与 R109 不冲突（R109 未改验收口径），属历史快照。

## 4. 已核对无冲突项

- **Q24 §7 待集成索引引用完整**：15 个分支（`qwen/layernorm-ncl1d`、`qwen/preflight-budget-zero`、`parent/p3-contract-tests`、`qwen/v1-release-matrix`、`qwen/device-verify-audit`、`qwen/v1-perf-protocol`、`qwen/v1-perf-ab-tool`、`ds/p2-gemm-shapes`、`ice/batch-r110`、`qwen/maxmin-ncl1d`、`qwen/softmax-ncl-axis2`、`ice/p2-codegen-audit`、`ice/p2-rowfallback`、`ice/p2-tma-fields`、`ice/p3-runner-audit`）与 34 个提交（含 `bc06e24`/`c9c55c7`/`ab50f39`/`83c9905`/`6ca16ad`/`dd544fa`/`ba8f929`/`260e716`/`1dbf705`/`e060a1b`/`532a825`/`243a8f7` 等）经 `git rev-parse --verify`/`git cat-file -e` 实测**全部存在**。
- **关键路径存在**：`tools/xmnpu_compile.py`、`xmnpu_graph_compiler.py`、`xmnpu_onnx_min.py`、`xmnpu_onnx_importer.py`、`xmnpu_p4_evidence.py`、`xmnpu_ulp_report.py`、`check_device_queue_evidence.py`、`xmnpu_e2e_model.py`、`xmnpu_doc_counts.py`；`notes/xmnpu-p4-device-rerun-20261228.md`、`xmnpu-p4-final.md`、`xmnpu-v1-acceptance.md`、`xmnpu-p4-ulp-fix.md`、`xmnpu-p3-sdk-sync-20261228-r109.md`；`models/models.json`、`models/reports/p4_bench.json`、`models/reports/e2e_evidence_20261223/`、`sdk/xmnpu/`、`sdk/npu/` 实测均存在（唯一 MISS 为 gitignore 的 `artifacts/`，见 P3）。
- **Gate M0–M4 状态一致**：Q24/Q20/验收/README 一致——M0 PASS、M1 PASS（5/5）、M2 未达（GEMM/Transpose/通用 Conv 生成 MISSING，性能未达 70–80%）、M3 部分达成（1080p 自动 62 段 + memplan 4.11× 达成；融合/异步流水/常驻 runner 未交付）、M4 项1 PASS、项2/3/4 PARTIAL。
- **模型计数口径一致**：Round 92 口径「真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列（独立门禁 5/5）；tinyyolov3 非目标 local fail；23 模型注册表 device_pass 22 = 17 + 5」在 README :21/:208/:209、Q24 §3、Q20 §3/§6、验收顶部注一致。
- **memplan 4.11× 为当前默认**：README :209、Q20 :13/:92、Q22 :14、验收 §0（:611/:614）、toolchain-status §24（:540/:548，2026-12-22 写覆盖证明修复）一致；1.67× 仅存于已标注历史快照（验收 §1–§5）与 final-report §17（见 P2）。
- **Path C 裁定一致**：roadmap :17、验收顶部注（:5 区）、`notes/xmnpu-p4-ulp-fix.md` §0、Q24、Q20 一致（验收 2 PASS Path C、验收 3/4 PARTIAL、严格 ULP 仅诊断）。
- **README/路线图/状态已同步 R109**：README :23–29 Round 109 节、roadmap :17 Path C、toolchain-status §163（:2816，Round 109）均存在且与 R109/`532a825` 一致；README 未见过期「下一步/数量/测试结果」。

## 5. 限制

- 只读审计：未修改任何既有文件（README/路线图/状态/final-report/AGENTS/分支文档均未改）、未触设备、未 push、未 checkout 其他分支。
- 分支文档（Q20/Q21/Q22/Q24）原文来自 `git show <ref>:<path>`，非工作树文件；其结论以各自基线（Q20/Q21/Q22 = `243a8f7`，Q24 = `532a825`）为准。
- 计数核验基于 worktree（`532a825`）磁盘与 `git ls-files`/`git ls-tree`；`artifacts/` 因 gitignore 不在 worktree，QA 复现性以主仓存在性佐证。
- 未逐条核验 400+ 文件，仅对文档抽取的关键路径/分支/提交做存在性核验；未运行测试/设备命令。
- 本笔记为新增文件，不修改 `docs/xmnpu-v1.0-release-notes-draft.md` 本身。

## 6. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/qwen_docs_audit"
# 计数（worktree 无 mlvenv，用主仓 Python）
"/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python" tools/xmnpu_doc_counts.py --json
# m1_*.json 计数：93 总 / 18 主报告
git ls-tree -r --name-only 532a825 -- models/reports/ | grep -c 'm1_.*\.json'   # 93
ls models/reports/m1_*.json | grep -vc '_history_'                              # 18
# Q24 §7 分支/提交存在性
for b in qwen/v1-release-notes qwen/v1-release-matrix qwen/device-verify-audit qwen/v1-perf-protocol; do git rev-parse --short "$b"; done
git cat-file -e bc06e24 && git cat-file -e c9c55c7 && git cat-file -e ab50f39 && git cat-file -e 83c9905 && echo OK
# 关键路径（唯一 MISS 为 gitignore 的 artifacts/）
test -e artifacts/xmnpu/qa/run_local_tests.py || echo "MISS artifacts (gitignored, .gitignore:5)"
# 口径冲突定位
grep -n "≤1–2 ULP" AGENTS.md                       # :14, :78
grep -n "1.67×\|4.11×" notes/xmnpu-v1-acceptance.md README.md
grep -n "18 个真实 ONNX\|166/166\|53/53\|未真机" docs/final-report.md   # :396/:403/:388
```

---
_最后更新：2026-12-28（Q26 只读文档一致性审计；未触设备、未改既有文件、未 push）。_