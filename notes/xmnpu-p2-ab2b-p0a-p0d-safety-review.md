# P2-AB2b-P0A/P0D-safe 安全与代码独立评审（beam，主机只读）

基线 cdb404b → 复审 ds 891500d；仅新增/更新本笔记，未触设备/未改代码/未 push。

## 结论
- **P0-A 计划绑定阻断已消除**：891500d 改为 per-variant 新 plan（`p0a_plan(variant)`，新 ELF 文件名/新 marker/新 plan SHA），guard 不再使用 B8 plan SHA `97540bcb…` 作为 P0-A pinned SHA；marker、ELF token、ELF SHA、plan SHA 必须一致。
- **P0-A V1/V3：可进入单窗候选，但不批准设备窗**；仍需 lead 逐窗批准 + 健康/boot_id/runner SHA 门 + 超时 30 + 单次无重试。
- **P0-A V2：保持禁止排窗**（DEFERRED/NOT SCHEDULABLE；`--run`/`--dry-run`/`run_once` 全部 hard-refuse）。
- **P0-D-safe：PASS 合预期**（out 16384 B，out[0:4096] 与 expected `a3521e7e…` 逐字节一致，h1_exact，max_abs=0，boot_id 不变，cleanup ok）。
- P0-B / 原 W4b-lite 继续暂缓；窗口语义未定时不测 box 超窗/跨窗。

## 891500d 复审要点
1. P0-A 新 plan：`tools/xmnpu_p2_tma_probe_p0a.py` 新增 `p0a_elf_token()`、`p0a_plan_name()`、`p0a_plan_sha256()`、`p0a_plan(variant)`；ELF 文件名由新 SHA 前缀派生，plan 头含 P0-A marker/contract，且显式拒绝 B8 marker。
2. Guard 绑定：`tools/xmnpu_guard.py` 现为 `AB2B_P0A_PLAN_SHA256` 字典（V1/V3/V2 各自 SHA），`AB2B_P0A_ELF_TOKENS` 由 ELF SHA 派生；布局检查 node ELF token 为 variant 新 token；marker 变体与 ELF SHA 不一致时 hard fail。
3. 旧 97540bcb… 仅作为 B8 自身 plan SHA 与注释引用，不再是 P0-A pinned binding；P0-A marker 文本必须匹配对应新 plan SHA。
4. V2 防误排窗：meta/contract 新增 `deferred`、`device_schedulable`、`status=DEFERRED_NOT_SCHEDULABLE`；runner `_assert_schedulable()`、`_dry_run()`、`main()` 对 V2 hard-refuse（rc=4），`run_once()` 直接抛错。
5. P0-D-safe 未受影响：仍复用 W4b-lite ELF `9bda4e7d…`，plan `b1ac99de…`，B 窗 `[0x8000,0xC000)`，H1 最大读尾 `0x9800`，比较 4096 B；guard strict waived=12 / no-waiver errors=12。
6. 测试：lead 复核 P0A 33/33、P0D 31/31、guard 214/214 PASS；本评审静态核对与上述代码一致。

## 单窗建议
- **P0-D-safe**：已完成 PASS，无需再窗；结果符合 H1/oracle，未越界、无重叠。
- **P0-A V1 → V3**：每次一个窗，lead 明确批准后执行；成功判读为 row0 2048 B 逐字节一致且 rows1..7 为零；失败任一即 FROZEN（mismatch / nonzero rows / NaN/Inf / short / oob / timeout / runner SHA 或 lock 门失败 / 健康变化），保留证据、不重试、不切变体。
- **P0-A V2**：继续禁止；C f10 bits3:1 3→6 可能切换 C_SETUP 23→24 词，窗语义未定时不得验证。
- **P0-B / 原 W4b-lite**：继续暂缓，直到窗口 size 编码确定。

## 声明范围
仅主机只读评审；未触设备、未 push、未改代码；仅更新本笔记并提交。后续仍需对 lead 批准的每个 V1/V3 窗做安全门。