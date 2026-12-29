# Q92：Q91 AB2b 台账更新（`ef51f29`）独立复核（主机只读离线；不触设备/不改 Q91 笔记或代码/不 push）

> 复核基线：worktree `.worktrees/qwen_ledger_review` 分支 `qwen/p2-ab2b-ledger-review` @ `ef51f29`；主仓 `b79b873`/R131。方法：主仓 artifacts/证据 `wc -c`/`sha256sum` 复测 + `git show` 对照各参考分支提交（Q88 `505f8d7`/Q89 `ea5fb7c`/Q90 `2be7ad2`/P0-B `e6aa867`+`a3bae01`/W4b-lite `97b3b39`+`0566b9d`/beam 重排 `e6723d7`+`43c3cb8`/Q55 `4be3a1f`）。

## 结论

**Q91 可集成，但需先小修（P1 2 处）**。4 处 size 更正、5 处过期记录、新增 M8N/W2 SHA 行、§8 离线待集成条目均复测一致、无过度声称（W2 FAIL/单窗性质/Q90 降级标注均正确）；但 2 处事实/顺序错误须在入 main 前修正，否则会误导集成引用与设备窗规划（涉安全）。

## 核验结果（通过项）

- 4 处 size 更正 ✓：W2 ELF 2656B/plan 888B、W3 ELF 2656B/plan 943B，与主仓 `artifacts/xmnpu/p2gemm_static/ab2b_w2|w3/` 落盘文件一致，SHA 不变（内容相同→size 必相同，判为 size 记录错误成立）。
- 新增 M8N/W2 SHA 行 ✓：input/expected/out[0:4096]/ELF/plan 大小与 SHA 全部与落盘一致（M8N out==expected `6a421aa8…` 16384B bit-exact；W2 out[0:4096] `be5f395d…`≠expected `ecb21665…`，row0 `589d7245…`/row1 `43e7765b…` 复算一致）。
- B8/Probe-A/M8N 产物目录存在 ✓（各 6 文件，SHA 与 §2 表一致）；5 个证据目录存在且文件数正确（b8/m8n/w3/w4a 8 文件、w2 9 文件含 FROZEN.json）；`.gitignore:5`=`artifacts/` ✓。
- P0-B plan `610d21f8…` 确实未落盘 ✓（无 p0b 产物目录，仅 P0-B 笔记第 21 行记录）；W4a 单窗事实与笔记/证据一致 ✓（out==expected `66878cb4…`、ts `20261229_031000`、证据 8+产物 6 文件）。
- §8.2 引用 ✓：Q88(81 行)/Q89(79 行)/Q90(30 行)/P0-B(38 tests、waived=18、未上机)/W4b-lite(39 tests、waived=12、device NOT RUN)/Q55(笔记经 `e85869f` 已在 main、内容相同)——提交内容与 Q91 描述逐条吻合；上述分支提交均非 main 祖先、`e85869f` 为祖先 ✓。
- §8.4 Route A ✓：22 文件、ok=True、vs_f32 max_abs=0.0013637542724609375（atol/rtol=0.02）、runner sha `6cccfb7a…` sha_verified=true、finished_at 2026-12-29T05:20:24+0800、M=4/K=256/N=128。
- §6 guard 行号陈旧警告合理 ✓（实际行号已漂移：AB2a 4569/7917、Probe-A 7957、B8 7994/8000、PLAN_AB2B_B8 1770-1772、REVIEWED_P1 742）。

## 必须修正项（P1，入 main 前）

1. **Probe-A 证据目录"仍缺失"错误**（第 26/128/203 行）：证据目录实际存在于 `artifacts/xmnpu/qa/tma_probe_a_evidence_20261228_202152/`（8 文件，result.json out_full_sha256 `3a008b10…2400` 与 §1.2 一致、ts 与 20:21:52 一致）；Q91 按原笔记错误路径 `p2gemm_static/evidence_tma_probe_a_…` 搜索后误判缺失。修正：第 128/203 行末句改为"证据目录实际存在于 `qa/tma_probe_a_evidence_20261228_202152/`（8 文件、out_full_sha256 与 §1.2 一致）；原笔记路径/命名有误，该路径确实缺失 [Q92 校正]"；第 26 行加同校正注。
2. **§8.5 第 3 条"建议顺序 P0-B→P0-D"与 Q90 后 beam 重排冲突**（第 233 行）：此为 Q90 前 W4b-lite 评审 `0566b9d` 建议，已被 `e6723d7`/`43c3cb8` 取代——P0-B 与原 P0-D 有条件批准撤回/改为暂缓（仅离线工件保留、不得 --run）；修订顺序：P0-A V1→V3→V2 → P0-D-safe（B box8 窗 [0x8000,0xC000)、plan SHA 必新）→ 仅窗语义仍不定时运行时 dump/厂商文档 → 窗语义确定后再评 P0-B/P0-C。修正：第 233 行末句替换为上述新顺序（注明原建议已被取代）；§8.2 末尾（第 215 行后）插入重排条目："`e6723d7`(+104 行)/`43c3cb8`(+17 行)：Q90 后安全重排+实现级补丁规格，P0-B/原 P0-D 暂缓，未入 main"。

## 可选改进（P2，不阻塞）

- 第 184 行（§6）"Probe-A/B8 产物文件本体（主仓缺失，无法复测）"加"（已被 §8.1 复测取代）"。
- 第 41/42/47/56 行"cherry-pick 入 ice/batch-r118（待 ff main）"已在 main `b79b873`（§8.1 已核实），可加"（已入 main）"。
- 第 222 行"Q90 后等待 beam 重排/lead 批准"——beam 重排已存在（`e6723d7`/`43c3cb8`），等待的是 lead 批准，措辞微调。

## 建议

**先修 Q91 再集成**：P1 2 处为事实/顺序错误，且台账供 lead/集成与最终报告引用；不修则 P1-1 会致误判 Probe-A 证据丢失、P1-2 会给出与现行安全重排冲突的设备窗顺序（涉安全）。修正量极小（4 处小改），无需重写历史；修后可随 R132/R133 批照常 cherry-pick/集成。
