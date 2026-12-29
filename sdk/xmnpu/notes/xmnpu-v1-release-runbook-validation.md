# xmnpu v1.0 发布执行手册校验（Q86）

> 基线 main `6568c9f`（R129）；分支 `qwen/v1-release-runbook-validation`；2026-12-29；主机离线只读，未触设备/未 push/tag，未改代码/验收，仅新增本笔记。对象：Q84 手册 `ff2e648:notes/xmnpu-v1-release-runbook.md`（60 行）；引用 Q76–Q83（`dcb88b9`…`24e5a9f`，均未入 main）。

## 1. 结论：总体可执行，需 7 处文档级修正（无代码/验收改动）
§2 门命令/路径全部存在，期望计数实测吻合（guard 214、Route A 18/23/34/6、QA 30、SDK 24.3MB、全仓 88.4MB）；D1–D9 与 Q78 §2 逐项一致；占位/基线 hash/无「已批准」措辞正确。主要问题：门 6 范围未定义且 R131 后仍余 2 notes 漂移、§4 ELF/bin 表述不全、symlink 提示漏 venv/golden、qa_repro 未入门、tools/npu·fsr412 排除未确认（Q85）、Q81 :47/:48 归属颠倒。

## 2. 逐项核验（§2 绿色门）
| 项 | 结果 |
|---|---|
| runner `artifacts/xmnpu/qa/run_local_tests.py` | ✓ 主仓存在（gitignored `.gitignore:5`）；TESTS=30 项含 4 tma_probe；results.json 最近 30/30 ok=True →「30/30」成立（AGENTS 26 为旧口径=D2） |
| `tools/test_xmnpu_guard.py` | ✓ 实跑 Ran 214 OK PASS → 214/214 成立 |
| Route A 四项（dev_verify_gemm_oc/bundle/flatten_batch/lower_graph_f32_failclosed） | ✓ 均存在且实跑通过：18/18、23/23（SUMMARY PASS=23）、34/34（PASS=34）、6/6 |
| csrf 扫描 | ✓ 全仓仅命中 `sdk/docs/onfix_1063667.html:6`；当前未掩码（REDACTED=0），Q83 `24e5a9f` 版已掩码（REDACTED=1）→「R131 后口径」正确，R131 前门 5 必失败 |
| `git archive` 体积 | ✓ 实测 sdk/xmnpu=25,466,880B≈24.3MB、全仓=92,723,200B≈88.4MB，与 Q82 §2 完全一致 |
| `xmnpu_doc_counts.py --json` | ✓ 存在/支持 --json/自声明只读，实跑输出正常 |
| cmp 镜像 | △ notes 同名 522 文件名称完整（Q80 §4#6 缺件已补）；6 漂移中 Q83 仅修 4，layernorm（297,300,692 vs 297,300,077）与 negabs（占位 297019? B vs 297003629）R131 后仍漂移 → 门 6 必失败 |
| worktree symlink 提示 | △ 方向对但不全：缺 ①runner ②`tools/mlvenv`（`.gitignore:18`，门命令直接引用）③golden npz（`.git/info/exclude:12` 本地排除，仅 .gitkeep tracked）④artifacts ELF 语料（guard 读取） |

## 3. §3–§7 模板与引用
- §3 D1/D2/D7 均条件措辞（批准→/未批准→）+§7 停止条款 → 不会被误当默认执行 ✓；无「已批准/已授权」措辞（仅「不写『发布批准』」禁令）✓；§4/§6 模板明示「不执行」、push/tag 需用户批准 ✓；`sdk/xmnpu/tools/xmnpu_compile.py` 存在 ✓。
- 引用均有效：Q74 §4（`17cc6dd`）、Q81 §2（`c1839d1`）、Q82 §2（`bd4e749`）、Q79 项 3（`3561662`）、Q75 §4（`1245fef` 在 main）、Q22（`83c9905`）、Q80 §2/§3；`<R130>`/`<R131>` 不写死 hash ✓；R129=`6568c9f` 与 main 一致 ✓。
- △ Q81 §2 的 :47/:48 字符串归属颠倒（实际 :47=「本地 QA 26 项」、:48=「26/26（或更新后的全量清单）」；R127→R129 无行号漂移）——手册仅引行号不受影响，R130 执行时需按行重映射。

## 4. 缺失前置与风险
1. 门 5（敏感扫描）R131 合入前必失败（当前未掩码）——建议 §7 明示「R130/R131 合入前不跑门」。
2. 门 6 R131 后仍必失败（2 notes 漂移 + README.md 按 Q79 有意不同：根 377 行 vs SDK 1620 行）——「同名文档」须排除 README 或限定 notes/ 镜像集，并先同步余 2 漂移。
3. tools/npu、tools/fsr412 C 类排除未确认（Q85 待）；Q82 §5 记 ~78 文件 only-in root tools/npu（疑有意排除/需 lead 确认）。
4. QA runner gitignored → 干净检出不可复现（Q26 MISS，D2 关联）；§3 提「qa_repro 预检」但 §2 门未含 `tools/test_xmnpu_qa_repro.py`（Q78 §3.4 列有）。

## 5. 建议修正清单（供 R132/手册更新）
1. 门 6 加范围定义：cmp 仅限 notes/ 镜像集（522 同名文件），排除 README（Q79 有意不同）；R131 前同步 layernorm/negabs 2 漂移或注明例外。
2. §4「ELF/bin 仅预期 FSR4 权重分片」改「FSR4 权重分片 + tools/npu shim .so（3，ARM ELF）+ .spv（6）（Q82 §2 口径）」。
3. worktree 提示明列 4 类缺失（runner/mlvenv/golden npz/artifacts ELF），或规定「主工作区跑」为唯一口径。
4. §2 门补 `tools/test_xmnpu_qa_repro.py`（Q78 §3.4 口径）或并入门 2。
5. §4/§6 加一行「tools/npu、tools/fsr412 是否随包待 Q85 确认」。
6. §7 加「门 5 于 R131 合入前必失败（onfix token 当前未掩码），合入前不跑门」。
7. D2 行注 Q81 §2 :47/:48 归属颠倒，R130 执行按行重映射。

_Q86：主机离线只读；实跑 guard/Route A 四项/doc_counts（均 host-only，未触设备）；未 push/tag/改代码；主仓与 worktree tracked 均 clean。_
