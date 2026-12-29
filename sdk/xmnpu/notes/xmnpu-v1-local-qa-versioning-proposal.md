# Q73：本地 QA runner 纳入 git 版本控制方案审计（只读，不实施）

> 日期 2026-12-29；worktree `.worktrees/qwen_qa_versioning`（分支 `qwen/v1-local-qa-versioning-proposal`，基线 `6a118e5`=main/R126）。主机只读离线；未触设备、未改 runner/.gitignore/代码、未 push。仅新增本笔记并提交。

## 1. 现状

- **runner 未跟踪**：`artifacts/xmnpu/qa/run_local_tests.py`（112 行，6032 B）被 `.gitignore:5`（`artifacts/`）命中（`git check-ignore -v` 确认）；`git log --all -- artifacts/xmnpu/qa/run_local_tests.py` 空 → 从未入 git。M1（`1bef634`）提交说明自承"ignored路径，主仓已同步"，diff 仅 3 文件（notes/test_m8n/guard），runner 26→30 改动未入库。Q72（`8e7fe2c`）P1-① 已记此缺口。
- **30 项清单**：runner `TESTS` 在 `:22-53` 共 30 条；4 新条目 `:47-50`（p2_tma_probe_m8n/w2/w3/w4a，各 300s，主机纯 Python）。30 个 `tools/test_xmnpu_*.py` 全部 git 跟踪（逐一 `git ls-files` 核实无 UNTRACKED）。
- **依赖**：runner 仅 stdlib（concurrent.futures/json/os/subprocess/sys/time）；解释器 `tools/mlvenv/bin/python`（`:16`，ignored `.gitignore:18`）；输出写 `artifacts/xmnpu/qa/logs/`+`results.json`（`:17-19`，ignored）。WS 根 = `__file__` 上溯 4 级（`:15`）→ 必须位于 `<repo>/artifacts/xmnpu/qa/` 才解析正确。4 新 probe 无设备/额外夹具依赖（Q72 §QA范围），故 runner 可独立于其他 ignored 夹具运行。
- **SDK 同步**：`sdk/xmnpu/` 无 `qa/` 目录、无 runner 拷贝；但镜像了 `sdk/xmnpu/tools/xmnpu_qa_repro.py`+`test_xmnpu_qa_repro.py`（tracked）。
- **tracked 镜像/发现工具已存在**：`tools/xmnpu_qa_repro.py`（525 行，tracked）内置 `QA_TEST_SCRIPTS` 26 名（`:59-65`，**过期**，缺 4 新条目）、`expected:26`（`:103`）、注释"26 项/:26-53"（`:56`，行号亦过期）；`driver_test_names()`（`:222`）解析 runner TESTS 并在漂移时警告（`:349`）→ 已能检出 26→30 漂移但内置清单未更新。
- **CI**：`.github/workflows/xmnpu-local-ci.yml` "Local QA" 步仅当 runner 存在才跑，否则 SKIP（"artifacts/xmnpu/qa is gitignored"）→ 新 clone 直接跳过本地 QA，仅跑 self-contained 子集。
- **文档引用**：`notes/xmnpu-qa-reproducibility.md`（9622 B）§1-§2 已系统记录 ignore 缺口与复现方法（`:11-13`/`:17-18`/`:52`/`:54`/`:58-59`），并承诺"不修改 .gitignore"。

## 2. 方案矩阵

| 方案 | 所需 diff（草案，不实施） | 向后兼容 | CI/新clone复现 | 风险 | 审批 |
|---|---|---|---|---|---|
| **A** gitignore 例外 | `.gitignore` 加 `!artifacts/xmnpu/qa/run_local_tests.py`（:5 后）；`git add -f` runner | 路径/命令不变，全兼容 | 新 clone 自带 runner → CI "Local QA" 实跑 30 项 | 低；破"artifacts 全 ignored"先例，后续清单改动需提交 | **需批准**：.gitignore 属硬约束邻接，qa-repro note §52/§54 承诺不改 |
| **B** 移到 tools/ | runner 移 `tools/run_local_tests.py` + 修 WS（:15 上溯级数）或留 artifacts 兼容 wrapper 转发；更新 AGENTS/CI/qa-repro 引用 | 需 wrapper 才兼容旧命令 | 新 clone 自带（tools/ tracked） | 中；WS/wrapper/多文档引用需同步，易漏 | 需批准（改 AGENTS 命令、CI） |
| **C** tracked 清单为源 | 扩展 `xmnpu_qa_repro.py` 为 30 项真源 + runner 消费该清单/由 tracked 脚本生成 driver；artifacts 仅运行入口 | runner 路径不变 | 清单入 git；runner 仍 ignored 除非配 A | 中；解耦清单与 ignored 路径，长期最优但工作量大 | 需批准（改 tracked 工具语义） |
| **D** 维持 ignored+文档 | 无代码 diff；仅同步 26→30 文档（见 §3） | 全兼容 | 新 clone 仍不可复现 QA（P1-① 未解） | 最低；核心缺口保留 | 文档同步需 AGENTS 批准；不改 ignore 无需 |

## 3. 26→30 文档同步清单（区分历史/当前）

**应改（当前计数声明）**：`AGENTS.md:47`（"26 项"）/`:48`（"26/26"）/`:112`（"当前 26 项"）—硬约束文件需批准；`notes/xmnpu-toolchain-status.md:49`/`:344`（命令引用"26 项/~35s"）；`tools/xmnpu_qa_repro.py` `QA_TEST_SCRIPTS`（`:59-65` 加 4 名）/`:56` 注释（26→30、行号 :22-53）/`:103` expected 26→30/`:100` 路径串/docstring `:3`/`:5`/`:19`/scope "qa26"（`:78` 等）/`:458` 描述 — tracked 工具需 SDK 镜像同步 `sdk/xmnpu/tools/xmnpu_qa_repro.py`；`notes/xmnpu-qa-reproducibility.md` 标题/§1-§2 当前项数处（`:1`/`:3`/`:7`/`:11`/`:24`/`:45`/`:58-59`），历史 Q21"25/26"（`:32`）保留；`sdk/xmnpu/notes/xmnpu-general-compiler-roadmap.md:63`（"工具链回归 26/26 保持"验收口径）。

**不改（历史事实，逐轮/逐任务回归记录）**：`README.md` Round 93–108 各轮"QA 26/26"、`sdk/xmnpu/CHANGELOG.md`/`sdk/xmnpu/README.md` 各轮验证记录、`sdk/xmnpu/notes/xmnpu-guard.md` 数十处"26/26 PASS"、`sdk/xmnpu/notes/xmnpu-integration-qa.md:7`/`:26`、`notes/xmnpu-v1-acceptance.md` Round 108–116 集成事实注、`notes/xmnpu-toolchain-status.md` 各历史小节（`:12`/`:309`/`:311`/`:375`/…/`:1800`）—均为"该轮当时实跑结果"，改则伪史；`sdk/docs/final-report.md:387`（点时交付报告快照）建议保留或加注；`artifacts/xmnpu/p3fusion/runner_r0_evidence.md`（ignored 历史证据）不改。

## 4. 推荐最小步骤与审批点

**推荐**：R128 先**只同步文档 26→30**（§3"应改"清单），**不改 .gitignore、不提交 runner**；runner 版本化（方案 A）defer 到 lead/用户裁决。理由：(1) AGENTS.md 属硬约束、qa-repro note 承诺不改 ignore，方案 A 需显式批准；(2) 文档同步即可消除"当前计数"误导，CI 已容忍 runner 缺失；(3) 方案 A 是后续最小 git-复现修复（1 行 ignore 例外 + `git add -f`，向后兼容、CI 自动实跑），但破先例须批准；(4) 方案 C（tracked 清单为源）长期最优，可作 v1.x 后续。

**需 lead/用户批准**：① `AGENTS.md:47`/`:48`/`:112` 26→30（硬约束文件）；② 是否采用方案 A（`.gitignore` 例外 + 提交 runner）—qa-repro note §52/§54 承诺不改 ignore，需显式豁免；③ CI 是否需改动（当前 SKIP 逻辑；若 A 落地则新 clone 实跑 30 项，无需改 CI，但需确认）；④ `tools/xmnpu_qa_repro.py` 清单 26→30 + SDK 镜像同步（tracked 工具语义）。

## 5. 开放问题

- runner 入 git 后 logs/results.json 仍 ignored（输出不入库）——是否符合"QA 结果可复现"口径？（建议：结果不入库，清单入库即可复现。）
- 方案 C 中"tracked 清单为源"是否要求 runner 改为消费 `xmnpu_qa_repro.py`，还是独立生成？需定。
- `notes/xmnpu-qa-reproducibility.md` 是否升级为"runner 已入库"后的新复现口径（§4 运行命令/§5 清理）？
- doc_counts 工具未硬编码 QA 计数（实测 sdk disk file_bytes==30 无关），同步无需改计数工具。

## 6. 引用

- runner：`artifacts/xmnpu/qa/run_local_tests.py:15-19`（WS/PY/QA/LOGS）、`:22-53`（TESTS 30 项）、`:47-50`（4 新 probe）
- ignore：`.gitignore:5`（artifacts/）、`:18`（mlvenv）；`git check-ignore -v` 命中 :5
- tracked 镜像：`tools/xmnpu_qa_repro.py:56`/`:59-65`/`:103`/`:222`/`:349`；SDK `sdk/xmnpu/tools/xmnpu_qa_repro.py`
- CI：`.github/workflows/xmnpu-local-ci.yml` "Local QA" 步（SKIP if absent）
- 文档：`AGENTS.md:47`/`:48`/`:112`；`notes/xmnpu-toolchain-status.md:49`/`:344`；`notes/xmnpu-qa-reproducibility.md:11-13`/`:17-18`/`:52`/`:54`/`:58-59`；`sdk/xmnpu/notes/xmnpu-general-compiler-roadmap.md:63`
- 历史（不改）：`README.md` R93–108、`sdk/xmnpu/CHANGELOG.md`、`sdk/xmnpu/notes/xmnpu-guard.md`、`notes/xmnpu-v1-acceptance.md` R108–116
- 关联：Q72 `8e7fe2c`（P1-①/②）、M1 `1bef634`（runner 26→30 未入库）、Q27/Q26（qa-repro 笔记来源）