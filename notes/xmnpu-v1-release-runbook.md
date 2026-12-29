# xmnpu v1.0 发布执行手册（Q87，按 Q86 校验修正）

> 基线 main `6568c9f`（R129）；Q87 在分支 `qwen/v1-release-runbook-update` 修正 Q84 手册 `ff2e648`；2026-12-29；主机离线，未触设备/未 push，仅改本手册（不改代码/验收/.gitignore）。Q87 依据 Q86 校验笔记 `9d32588`。输入：Q76 `dcb88b9`、Q77 `86b7c18`、Q78 `9b60043`（D1–D9）、Q79 `3561662`、Q80 `8a5eee5`、Q81 `c1839d1`、Q82 `bd4e749`、Q83 `24e5a9f`、Q85 `a2846f7`、Q86 `9d32588`。R130/R131 独立集成中未入 main，本手册用 `<R130>`/`<R131>` 占位，不写死未发生 hash。

## 0. 当前事实（基线 6568c9f，非计划）
- 验收 1 PASS（17=15 f16+2 int8 真机）、2 PASS（Path C）、3 PARTIAL、4 PARTIAL（子集内 PASS）；Gate M0/M1 PASS、M2 未达、M3 部分、M4 项1 PASS 余 PARTIAL。v1.0 只能以「草案+明确限制」发布，不得写「发布就绪/M2 达成/严格 ULP PASS」。
- QA 30/30（runner `artifacts/xmnpu/qa/run_local_tests.py` 被 gitignore）、guard 214/214；f00/f10 描述符语义未解码、C box>1 被阻、B 窗未解；D1–D9 待用户决定；D7 证据现 ignored+manifest 默认待批；无同精度设备 A/B、无 ORT GPU/xnnl 基线（验收 3 PARTIAL 根因）；M8N 仅设计。

## 1. 发布前决策门（D1–D9 全表见 Q78 `9b60043` §2，此处不复制）
| ID | Q78 默认建议 | 获用户批准后改什么（提交类型） |
|---|---|---|
| D1 AGENTS ULP 措辞 | A 统一 Path C | AGENTS.md:14/:78 按 Q74 §4 verbatim（Q81 §2）；硬约束文件，文档批提交 |
| D2 QA 26→30 | 先文档同步 | AGENTS.md:47/48/112、roadmap:63（触验收口径需批准）；runner 入库（方案 A）另行 defer |
| D3 验收 3 A/B | 不开设备窗→维持 PARTIAL | 若开窗：Q22 协议+Q75 §4 执行，设备证据提交（需单独授权） |
| D4 接受 PARTIAL 发布 | A 草案+限制 | 纯措辞：release-notes §6；无代码改动 |
| D5 M2 延后 v1.x | A 延后 | 发布声明明确 M2 未达；无代码改动 |
| D6 R1c runner 默认化 | A 保持 opt-in | 发布声明注「计时需显式 --runner」；无代码改动 |
| D7 证据归档 | A 最小 tracked+manifest | `models/reports/evidence_archive_*/`（Q80 §3，≤20 文件约 0.17–0.42MB 全文本）；触 .gitignore 边界需批准 |
| D8 M8N 产品化 | B 延后 | v1.0 不含 M8N 生产化，注「探针/设计非生产功能」；无代码改动 |
| D9「Z 支持」澄清 | 先澄清 | 澄清前发布声明不写任何「Z 支持」表述 |
- 硬约束：未获用户明确批准，不得改 AGENTS ULP 措辞、CLI 默认、验收判定/阈值/waiver、`.gitignore`/证据入库、M8N 产品化、R1c 默认、「Z 支持」；均为纯用户决策项。D1/D2/D7 均未获批准，本手册不写「已批准/已授权」。
- 行号注（Q86 §3）：Q81 §2 的 AGENTS :47/:48 字符串归属颠倒——实际 :47=「本地 QA 26 项」、:48=「26/26（或更新后的全量清单）」（:112=「当前 26 项」）；R130 执行须按行重映射，本手册仅引行号不受影响。

## 2. 合并收口与绿色门（R130/R131 及后续批合入 main 后执行）
- 等待 `<R130>`（Q76–Q81 集成+文档修正）与 `<R131>`（Q82/Q83+待合入审计）合入，确认指向的最终 commit hash 并记录；出现回归按 §7 停止。
- **R131 合入前不跑本组门**：门 5（csrf 未掩码）与门 6（余 2 notes 漂移）必失败，详见 §7；门 5 通过条件=`<R131>` 之后。
- 绿色门（唯一口径：在新主工作区跑；worktree 缺 4 类夹具——①runner `artifacts/xmnpu/qa/run_local_tests.py`（gitignore）②`tools/mlvenv`（.gitignore:18）③golden npz（.git/info/exclude:12，仅 .gitkeep tracked）④artifacts ELF 语料（guard 读取）——如需在 worktree 跑须只读 symlink 指向 main，跑完清理、保持 clean）：
  1. `git status` tracked clean；`git diff --check` 通过；
  2. `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → 30/30（含 tma_probe m8n/w2/w3/w4a）；qa_repro 预检 `tools/test_xmnpu_qa_repro.py`（文件存在，Q78 §3.4 口径）；
  3. `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` → 214/214；
  4. Route A（均 host-only 不触设备）：`tools/test_xmnpu_dev_verify_gemm_oc.py` 18/18、`tools/test_xmnpu_gemm_oc_bundle.py` 23/23、`tools/test_xmnpu_gemm_oc_flatten_batch.py` 34/34、`tools/test_xmnpu_lower_graph_f32_failclosed.py` 6/6；
  5. 敏感扫描：`git grep -n -i 'csrf[_-]*token'` 仅 `sdk/docs/onfix_1063667.html`:6 且值 `[REDACTED]`（通过条件：`<R131>` 合入后；R131 前未掩码必失败）；全仓无长 token 值；
  6. notes 镜像 cmp：仅比较 `notes/` ↔ `sdk/xmnpu/notes/` 同名集合（522 文件，root→SDK 单向）；排除 README.md（根 377 行 vs SDK 1620 行，Q79 有意不同）；`<R131>` 后须全部一致——先同步余 2 漂移 `xmnpu-p1-sdk-sync-20261225-layernorm.md`/`xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`（Q83 已修 4 篇另计，此 2 篇由 R131 补；本手册 `xmnpu-v1-release-runbook.md` 为 root-only 不在镜像集）；
  7. `tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --json` 与文档计数一致（sdk_xmnpu tracked count/bytes）；
  8. SDK 打包：`git archive` sdk/xmnpu tar ≈24.3MB ≪ 274MB 预算；全仓 tar ≈88.4MB（Q82 实测口径，合入后复核）。

## 3. 按批准项准备最终文档批（提交命名由 lead 定，如 R132；记录 hash/证据）
- D1 批准 → AGENTS.md:14/:78 用 Q74 §4 verbatim，release-notes §3:63 缺口注改「已同步」；未批准 → 保留措辞+注冲突，口径仍 Path C。
- D2 批准 → QA 26→30（AGENTS:47/48/112、roadmap:63、qa-reproducibility.md、release-notes:123、README.md:21、sdk/xmnpu/README.md:1236）+runner 说明（gitignored、qa_repro 预检）；未批准 → 保留 26+条件注。行号按 §1 行号注重映射。
- D7 批准 → Q80 §3 最小 tracked 集（manifest+result/sha 摘要，不做大体量）；未批准 → 维持 ignored+manifest，发布声明注「证据不随仓分发，复现需主工作区」。
- SDK 镜像同步（root→SDK，cmp 校验）；重跑计数/QA/链接/引用验证；中文提交并记录 hash；release-notes 状态行改「最终/候选」（不写「发布批准」）。

## 4. SDK/证据打包（命令模板，本手册不执行）
- `git archive --format=tar.gz -o xmnpu-sdk-<hash>.tar.gz <hash> sdk/xmnpu`；全仓 `git archive --format=tar.gz -o xmnpu-full-<hash>.tar.gz <hash>`（仅 tracked，无 ignored artifacts/models/venv/.worktrees/证据二进制/临时链接）。
- `sha256sum` 两包并记入 release artifacts；证据清单按 Q80 §2/§3（方案 A 或 D7 批准的最小 tracked 集），manifest 含路径/SHA-256/字节/日期/boot_id/runner sha/复现命令。
- 核验包内容：无 models/golden npz、无 runner、无 venv/pyc、无 .worktrees/_tmp；ELF/bin 预期口径（Q82 §2）：FSR4 权重分片 .bin（160，p00–p13+wgsl）+ tools/npu shim .so（3，ARM ELF，~53KB）+ .spv 着色器（6：FSR4 prepost 4 随 SDK、NPU Vulkan 2 属 C 类）+ .comp（2，C 类）。
- C 类（`tools/npu` 91 文件、`tools/fsr412` 4 文件）是否随 SDK 包待 lead/用户确认；Q85 建议不镜像（设备/逆向/二进制资产，增体积+二进制卫生顾虑），故 SDK 包预期不含 .so/NPU .spv/.comp（§6 同此口径）。

## 5. 可选的最终设备/验收验证（仅当用户批准且有明确单窗；本手册不执行）
- 验收 3 A/B 路径（Q78 §4/Q75 §4）：同精度设备 A/B（arms=base vs opt、warmup 排除+N=3–5 median、先精度后计时、固定频点可回退、.devlock 串行持锁、timeout、fail-stop 不重试同配置）；所需授权：用户批准+lead GO+设备单窗。
- 缺失基线：ORT GPU（现仅 CPUExecutionProvider）、xnnl 基线、手写 FSR4 同图同精度基线（短期不可得，可降级图级口径并获用户确认）。不把当前 PARTIAL 写成 PASS；本手册未触设备。

## 6. 发布动作（需显式授权，本手册不执行）
- GitHub push/上传/release 创建均需用户明确授权；tag 命名建议 `xmnpu-v1.0`（最终名待 lead 确认）；release/branch 名待 lead 确认。C 类（tools/npu、tools/fsr412）随包与否待确认（Q85 建议排除，见 §4）。
- 命令模板（不执行）：`git push origin main`；`git tag -a xmnpu-v1.0 <hash> -m "xmnpu v1.0"`；`git push origin xmnpu-v1.0`；release 上传用 §4 归档包+SHA256。发布后发现问题不自行删历史/改 tag，报 lead/用户按 §7 处理。
- 发布后验证：干净克隆→跑 §2 绿色门；归档解包→SDK `tools/xmnpu_compile.py --help`+最小 ONNX 编译（Q79 项 3 口径）；文档计数与最终 hash 记入发布声明。

## 7. 风险与回退（任一情况即停止发布）
- D1–D9 未决或用户不同意 → 停止，保留 WIP/分支，记录阻塞，不自行改口径/删历史。
- **R131 合入前不跑 §2 绿色门**：门 5（csrf）onfix token 当前未掩码必失败、门 6（notes cmp）余 2 篇（layernorm/negabs）未同步必失败；须待 `<R131>` 合入并同步 2 篇后再跑，门 5 通过条件=R131 之后。
- R130/R131 或后续批回归（QA/guard/cmp/计数不绿）→ 停止，不强行合入，报 lead；敏感扫描再命中（新长 token/凭据）→ 先掩码再复审，不带命中发布；最终 QA 失败 → 停止发布、保留证据与分支，不改验收判定凑通过。

## 8. 本手册未执行/未验证项 + open questions
- 未执行/未验证：任何 push/tag/设备操作；R130/R131 实际合入结果与 hash；D1–D9 实际决定；证据入库；SDK 包实际生成与 SHA；验收 3 A/B；发布后验证。Open questions：① R130/R131 最终 commit hash 与合入时间？② 最终文档批提交命名（R132？）由 lead 定？③ tag/release 命名（`xmnpu-v1.0`？）待 lead 确认？④ D7 最小 tracked 集与复跑 JSON 全量/摘要取舍？⑤ 是否开设备 A/B 窗与频点策略？⑥ C 类（tools/npu、tools/fsr412）是否随 SDK 包（Q85 建议排除，待 lead/用户确认）？
