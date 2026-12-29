# xmnpu v1.0 发布前仓库/SDK 卫生与敏感信息静态审计（Q82）

> 基线 main `6568c9f`（R129）；分支 `qwen/v1-release-hygiene-audit`；2026-12-29；主机离线只读，未触设备/未 push/未改代码·.gitignore·验收，仅新增本笔记。输入：AGENTS、Q78 `9b60043`、Q79 `3561662`、Q80 `8a5eee5`、R127–R129 sync。R130 文档修正未含（基线 6568c9f）。

## 1. 结论
- 发布前卫生**整体可接受**：无 P0；工作树 clean、无误跟踪大二进制、无真实持久凭据。
- 对外发布前建议处理 1 项 P1（onfix CSRF token 掩码/移除）+ 数项 P2（SDK 镜像漂移/README 标题/主工作区未跟踪 ignore）。

## 2. 统计
- tracked：2573 文件 / 90,708,537 B（86.5 MB）；`git archive` 全仓 tar 92,723,200 B（88.4 MB）。
- 最大 tracked top：models/reports/*.json（最大 2,892,997 B）、tools/xmnpu_guard.py 744,022 B、notes/xmnpu-toolchain-status.md 574,663 B——全为文本，无大二进制。
- 二进制类 tracked：160 .bin（516,192 B/0.5 MB，FSR4 权重分片 p00–p13+wgsl，预期参考链）；3 .so（tools/npu/shim，ARM ELF，共 ~53 KB，预期 NPU shim 快照）；6 .spv（着色器，小）。无 npz/onnx/tflite/pt/pth（0）、无 artifacts/models-prepared/.worktrees/rom/nx/out/tmp/log/pyc/tar/zip tracked；models/golden 仅 .gitkeep。与 .gitignore 及 Q79/Q80 一致。
- sdk/xmnpu：tracked 1023 文件 / 24,666,242 B（23.5 MB）；`git archive sdk/xmnpu` tar 25,466,880 B（24.3 MB）≪ 274 MB ✓。sdk/npu 242/0.6 MB；sdk/docs 36（含 onfix html）；sdk/device 7。top10 全文本/代码，无 evidence 二进制/artifacts/models/venv/npz/pkl。
- 274 MB：tracked/打包 23.5 MB ≪ 274 MB ✓；主工作区磁盘超 274 MB 全为 gitignored 产物（Q79 P2-③），打包须用 git archive/排除 artifacts。

## 3. 敏感扫描
- **无真实持久凭据**：区分大小写的 GitHub/AWS/OpenAI/Slack token 格式、Bearer+长串、BEGIN PRIVATE KEY 均 0 命中。
- 唯一真实 token 值（P1）：`sdk/docs/onfix_1063667.html`:6,462 CSRF token（保存的外部网页，会话级、非持久凭据，值已掩码/43 字符）；实际风险低，但属 tracked 文件内真实 token，对外发布前建议掩码/移除。
- 其余宽模式命中均噪声：CI 注释「不引用 secrets」（xmnpu-local-ci.yml:10、p4-noncnn.md:194/230、p4-sdk-sync-20261223.md:134）；TIM-VX 厂商函数 `calculateMd5Secret32`（tim/vx/graph.h:40）；robustness 负向测试 `parse_models("../etc/passwd")` 期望 E_INPUT（test_xmnpu_p3_compare.py:79+镜像）；ELF 文件名 token `AB2A_ELF_TOKEN="probe_…elf"`（xmnpu_guard.py:7940，大小写不敏感误报）；base64 数据块 BLK_34 巧合 `akia` 子串（fsr4_timvx_gen.cc:43，大小写不敏感）。
- /tmp 引用：全为临时 CI 日志路径（`/tmp/xmnpu_clean_ci_passes*`）+ AGENTS 政策语句，无 token/凭据文件写入 tracked 文档。

## 4. 仓库卫生/提交
- 审计工作树：clean，0 未跟踪/0 修改 ✓。
- 主工作区：6477 未跟踪项（多 .worktrees/_tmp/ kc_preflight_*、.tmp_qwen_ln/、.review_wt/）；`.worktrees/`、`.review_wt/`、`_tmp_reduceanyd_ice/`、`androguard.log` 均存在且**未 ignore** → 建议加入 .gitignore（不实施）；R130 正在主工作区集成，状态在变。
- 提交 R109–R129（抽 25）：全中文主题、0 非中文；描述清晰；抽样无 >100KB 异常大文件引入。

## 5. SDK 同步抽样（R127–R129）
- docs 镜像 0 差异；R129 关键文件（toolchain-status.md、r129 sync、final-report.md）root↔SDK IDENTICAL；notes 计数 522=522。
- **6 篇 notes 小型漂移**（root 含勘误/追加段未镜像到 SDK，各 1–10 行）：general-compiler-roadmap、mimo-xiaoai-assets-inventory、p1-layernorm、p1-negabs-layouts、p3-r109-sync、v1-release-matrix（P2：重同步或注明快照时点）。
- tools 镜像：~78 文件 only-in root tools/npu（NX 时代驱动，Q79「24 tools 未镜像/疑有意排除/需 lead 确认」已知区域，计数有出入）。
- sdk/xmnpu/README.md:1 标题仍「SDK 快照 2026-12-25 · Round 65」，正文已至 R129（行 6/12）——Q79 P2-① 过期项仍在（P2）。

## 6. 文档引用抽样
- README/final-report/SDK README 共 645 唯一路径引用；抽 18：15 存在、3 缺失全为 gitignored 产物（artifacts/xmnpu/fp8/exactconv_fp8.elf、artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/、nx/build-android/）+1 字面占位 `artifacts/...`。**无真实坏引用**；缺失属预期 gitignored（与 Q79「16 缺失全 artifacts/models」/Q80 一致）。

## 7. 问题分级与最小建议（不实施）
- **P0**：无。
- **P1**：① `sdk/docs/onfix_1063667.html`:6,462 CSRF token——对外发布前掩码/移除（实际风险低：会话级、非持久凭据；但属 tracked 真实 token）。
- **P2**：① 6 篇 notes SDK 镜像漂移→重同步或注明快照时点；② sdk/xmnpu/README.md 标题 Round 65→R129（Q79 遗留）；③ 主工作区未跟踪项（.worktrees/、.review_wt/、_tmp_reduceanyd_ice/、androguard.log、.tmp_qwen_ln/、.worktrees/_tmp/）加入 .gitignore；④ tools 镜像 ~78 文件缺口请 lead 确认是否有意排除。
- 最小修复（文档/打包清单，不实施）：发布前移除/掩码 onfix token；重同步 6 notes；更新 SDK README 标题；.gitignore 增补主工作区临时项；打包统一用 `git archive`（排除 artifacts/ignored 产物）。
- 注：Q79/Q80 遗留 P1（QA runner/设备证据 gitignored、golden npz 未跟踪、SDK 缺 models/）属 Q78 D2/D7 决策项，本卫生审计不重裁。

## 8. 边界/限制
- 仅主机/离线只读；未触设备/adb/su/NPU；未 push；未改代码/.gitignore/验收；仅新增本笔记并提交。
- 基线 `6568c9f`（R129），**不含 R130** 文档修正（独立集成中）；R130 落地后 README/计数/SDK 标题可能需复核。
- 敏感扫描为静态模式匹配+人工抽样核对，非穷尽；CSRF token 判定基于格式与上下文（会话级、保存网页），未验证其有效性（不触网/不触设备）。
- 主工作区未跟踪统计为只读 `git status` 快照，R130 集成中状态在变。