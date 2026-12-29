# R145 M8N guard 注释文案最小修正方案（Q127，主机只读，仅新增本笔记）
> 基线 worktree `254c2dc`(Q126) / main `f61f763`(R144)；只读审计，不改代码/工具/guard/SDK，不触设备，不 push。
## 1 矛盾定位（行号/函数/字符串性质已核）
- 纯注释可改：`tools/xmnpu_guard.py:4995-4996`（TEMPLATE_ELF_CONTRACTS M8N 条目注释 "device NOT RUN"）与 `:8284`（AB2B_M8N 块注释 "Device NOT RUN; policy findings are the same"）；均为 `#` 注释，不进任何字符串/输出。
- 已正确无需改：`:861-866` 注释与 `:867-868` REVIEWED_P1_ELF_SHA256 描述串已含 "device PASS 20261229_004200"；后者是进入 guard waived 输出的功能串（冻结 guard_summary.txt 实测含该串），不可改（已正确）。
- 功能串 R145 不改（报 lead）：`:4705-4709` TEMPLATE_CONTRACTS["tma_probe_ab2b_m8k8_f32"]["status"] 仍 "device NOT RUN"，被 test_xmnpu_p2_tma_probe_m8n.py:349 消费（仅断言前缀 "offline-structural policy, exact SHA binding only"，改后半不破测试，但属合同内容，越注释范围）；probe 工具 `tools/xmnpu_p2_tma_probe_m8n.py:173/:790/:1101` 为功能串（:173 或入冻结 plan meta，SHA 风险），不改。
- 其余 "device NOT RUN"（AB0/AB1a/AB1b/AB2a/W4bLite/P0A/W2 等）均真未跑设备，文案准确不改；main 无其他 M8N 相关残留。
## 2 最小修正建议（纯注释，英文措辞合文件风格）
- :4995-4996（2→3 行）：改为 `# P2-AB2b-M8N 8-node shared-B / K=8 probe (2026-12-29; device PASS` / `# 20261229_004200, per REVIEWED_P1_ELF_SHA256): exact-SHA-only template` / `# contract (same 192-word body as B8).`
- :8284：将 "Device NOT RUN; policy findings are the same" 改为 "Device PASS 20261229_004200 (16384/16384 bit-exact); policy findings are the same"（块或 +1 行），块余部（18 findings / --no-waiver FAIL 18 / 新 SHA / PLAN_AB2B_M8N_* hard）原样保留。
- 措辞原则：只记历史事实（device PASS + ts + bit-exact），区分 "guard 为 host-only 不执行设备"（description :16554 "No device access"），不夸大、不加未证结论。
- 不改：guard 逻辑 / waived=18 / --no-waiver 行为 / 合同名 / SHA / 阈值；冻结 `artifacts/xmnpu/qa/ab2b_m8n_evidence_20261229_004200/guard_summary.txt`（sha `dc49b303…` 实测符，含旧文案，按 m8n.md:143 留旧不改，以 result.json 为准）；SDK 镜像。
- 路径注：lead 所提 `p2gemm_static/evidence_tma_probe_ab2b_m8n_20261229_004200` 主仓不存在；实际冻结证据在 `artifacts/xmnpu/qa/ab2b_m8n_evidence_20261229_004200/`（8 文件；m8n.md:141-143 记原 worktree 路径为 ignored）。
## 3 应用补丁注意点与验证（主机，免设备）
- 行号会变，用上下文匹配非绝对行号；diff 应只含 `#` 注释行，无字符串/常量改动；`git diff --check` 查 whitespace。
- 验证与预期：`tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_m8n.py` 16 项全过（含 :349 status 前缀、:513-524 CLI "PASS (strict=True errors=0"/"waived=18"/"--no-waiver FAIL 18"）；`tools/mlvenv/bin/python tools/xmnpu_guard.py plan artifacts/xmnpu/p2gemm_static/ab2b_m8n/tma_ab2b_m8n_m8k8n512.xkg --elf-root artifacts/xmnpu/p2gemm_static/ab2b_m8n` 预期 PASS waived=18，加 `--no-waiver` 预期 FAIL 18（结果须不变）；QA `run_local_tests.py` 30/30 可选。
## 4 SDK 镜像现状与建议（R145 裁决，不执行）
- `sdk/xmnpu/tools/xmnpu_guard.py` 停 R132 `480846c`（15548 行 vs main 16721）：含 M8N（token/SHA/REVIEWED_P1 正确）但缺 P0A（0 vs 9 命中）与 P0B2（0 vs 121 命中）；镜像亦含同旧注释（:4864-4865、:8142）。token 无需同步（镜像 `AB2B_M8N_ELF_TOKEN` 与 main 一致）。
- 选项：A) R145 重镜像（字节同步 main guard.py + 相关笔记，更新 CHANGELOG）——一步到位但拉入 R132 后全部改动，diff 大，需字节比对 + guard/m8n 测试复核；B) 镜像另批处理，R145 仅改 main 注释。建议 B（R145 聚焦）；若选 A 须 cmp 逐字节并重跑验证。
## 5 R145 必做/可选与待 lead 决定
- 必做：main guard.py :4995-4996/:8284 纯注释修正 + 本笔记 commit；guard strict/no-waiver 复核不变；m8n 测试 16 项。可选：QA 30/30；ledger 生产条目（Q126 §4）。
- 笔记无需回改：m8n.md:143（guard_summary 旧文案仍真）、Q124 review:27 / Q126:28（历史审计记录，本笔记取代）。
- 待 lead 决定：① :4705 status 串是否同批修（合同内容，测试前缀不受影响）；② SDK 镜像 A/B；③ sdk/xmnpu/notes 镜像是否同批同步。