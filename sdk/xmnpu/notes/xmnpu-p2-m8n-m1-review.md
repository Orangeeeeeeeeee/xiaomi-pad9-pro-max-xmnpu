# Q72：M1（1bef634）独立复核 — M8N/W2/W3/W4a guard 文案与 QA 收尾硬化

- 日期 2026-12-29；复核 worktree `.worktrees/qwen_m8n_m1_review`（分支 `qwen/p2-m8n-m1-review`，基线 `1bef634`，父 `6a118e5`=main/R126）。只读离线 + 主机测试；未触设备、未改代码/测试/guard、未 push。
- 结论：**PASS**（M1 声称全部属实；两项 P1 跟进建议 R128 处理，不阻塞 M1 集成）。

## Diff 审计（git show 1bef634：3 文件 +56/−8）
- `tools/xmnpu_guard.py`（16 行 8+/8−）：仅 AB2b reviewed-P1 registry 注释/描述串更新设备状态；SHA 键 `2c789098…`/`fa430f55…`/`1b34824c…`、waived=18/18/11、合同名、阈值、`--no-waiver` 行为、验收口径均未变；无逻辑/分支改动。
- `tools/test_xmnpu_p2_tma_probe_m8n.py`（+6）：新增 `tma_a_p3_box_rows`/`tma_c_p3_box_rows` 负例，期望 `PLAN_AB2B_M8N_TMA`。
- `notes/xmnpu-m8n-guard-qa-hardening.md`（+42 新增）：记录与实测一致。QA runner 更新不在 commit（ignored 路径），与声称一致。
- 时间戳逐条核对既有 notes 全部一致：B8 PASS 20261228_225426（b8-implementation.md:158）、M8N PASS 20261229_004200（m8n.md:127）、W2 FAIL 20261229_011000（w2.md:170）、W3 PASS 20261229_020500（w3.md:142）、W4a PASS 20261229_031000（w4a.md:189）。
- 文案一致性：`test_xmnpu_guard.py` 不引用被改 SHA/串（无断言破坏）；m8n.md:143 已载 guard_summary.txt 旧文案属冻结证据；W2 串改 "W2/W3/W4a shared ELF" 与 w3/w4a notes 一致；:880 行内双条目格式经 `git show 1bef634^` 核实为 M1 前既有，非本次引入。

## p3[1] 现有校验依据（无新增分支，声称成立）
- 精确 P3 等值：B8 tools/xmnpu_guard.py:12251/:12287；W2 :12446/:12482；W4a :12667/:12704；M8N :12873/:12910（B==[512,8,1,1]、A/C==[512,1,1,1]，另 box bytes/window/launch/layout 全量等值；M8N A/C P2==[512,8,1,1] 亦核）。
- W3 复用 W2 checker 映射 `PLAN_AB2B_W3_*` 非豁免码（:12586-12600，:12596）；Probe-A B==[512,2,1,1] :12072、A/C :12094；AB2a 全==[512,1,1,1] :11915。
- 通用 TMA 检查 :10276-10283 仅查 p3[2]∈{1,4}/p3[3]，p3[1] 未泛化到任意 plan（设计 §2.5 已预期，缺口保留）。
- 新增负例实测命中 `PLAN_AB2B_M8N_TMA`；W2 测试含 b_p3_rows_1/4、a_box_rows_8、c_box_rows_2；W3/W4a 以 B box-rows 篡改命中 W3/W4A_TMA 并验证码映射。

## 测试/QA 实测（worktree，artifacts 临时只读 symlink，已清理）
- guard 214/214；M8N 16/16（1.4s）；W2 18/18（2.0s）；W3 30/30（4.2s）；W4a 46/46（10.7s）；AB2b 17/17（0.7s）；AB2a 269/269；preflight 65/65（26.5s，M1 验收项）。
- QA（主仓运行）：**30/30 PASS，37.2s，FAILS=[]**（M1 记录 38.2s，正常波动）。

## QA 范围与 ignored 影响
- 4 新条目 artifacts/xmnpu/qa/run_local_tests.py:47-50：命令/超时 300s/描述齐备，均主机纯 Python，无设备/额外夹具依赖。
- `artifacts/` 被 .gitignore:5 忽略，runner 从未入 git（git log 空）→ QA 30 项清单为主机本地状态，新 clone 不可从 git 复现；4 个测试文件本身在 git 可直接运行。影响中等。

## 对照 beam 设计（fc4c8dd §4 M1）
- 已完成：guard 合同合并（main 已有 :7994-8234 合同常量、:9828-9840 分发、REVIEWED_P1 条目）、QA 26→30（ignored）、p3[1] 精确等值覆盖、waiver 文案更新、notes。
- 未完成：docs/SDK 计数同步（AGENTS.md:47-48/112、toolchain-status:12/49/311/344、sdk/xmnpu/CHANGELOG.md 仍写 26）；p3[1] 通用化；f00/f10/C box>1/B 窗口/dispatch 语义仍阻塞；M2 未开始（graph_compiler/lowering 无 gemm_f32_m8k8/ab2b 痕迹）。

## 问题分级
- P0：无。P1：① QA runner ignored → 30 项不可从 git 复现（建议 R128 将 runner 纳入 tools/ 或调整 ignore）；② docs/SDK/AGENTS QA 计数 26→30 未同步（建议 R128；AGENTS.md 属硬约束文件需 lead 裁决）。P2：p3[1] 仅探针合同精确匹配未泛化（设计内可接受）；:880 行格式既有瑕疵。

## M2 前置缺口与建议
1. R128：docs/SDK/AGENTS 计数同步 + QA runner git 可复现性决策。
2. M2 本体：IR op `gemm_f32_m8k8_ab2b` + interpret 两步 rn oracle + lowering 8 节点共享 B + CLI opt-in + 诊断（E_GEMM_M8N_GEOMETRY/E_UNSUPPORTED_ATTR）；验收底线 conv 路径 SHA 不变。
3. 泛化阻塞：f00/f10 权威样本、C box>1 样本、B 窗口/dispatch 语义（不在 M2 范围）。
4. M3 设备窗需 lead 批准，建议先完成 Route A flatten/batch 真机。M1 可集成（仅 3 文件、guard 为文本级改动，cherry-pick 冲突风险低）。
