# P2-AB2b-P0A/P0D-safe 安全与代码独立评审（beam，主机只读）

基线 cdb404b / 分支 beam/p2-ab2b-p0a-p0d-review；未触设备、未改代码、仅新增本笔记。

## 结论
- **P0-A（V1/V3/V2）：阻塞，不得批准 `--run --confirm-window`。** Q93 发现 P0-A 复用 B8 plan `97540bcb…` 错误：plan node 行含 B8 ELF token `probe_ProbeAb2bB8M8K8N512F32_2c789098ea.elf`、首行含 marker `P2-AB2b-B8`；新 ELF 应派生新文件名与 plan SHA。当前 guard 仅 SHA 相等检查无法阻止语义混淆。
- **P0-D-safe：有条件进入单窗候选**（仍需 lead 明确批准 + 安全门），B box8 窗 `[0x8000,0xC000)`、H1 最大读尾 `0x9800 < 0xC000`、rows2..7 未定义、4096 B 比较、无重叠。
- **V2：禁止排窗**（C_SETUP 23→24 词模式切换可能越界/hang，窗语义未定时风险中-高）。
- V1/V3 仅在 P0-A plan 修复并复审后可重新评估。

## 发现（P0/P1/P2）

P0（阻断）
1. P0-A plan 复用错误：`tools/xmnpu_p2_tma_probe_p0a.py:109,207`；guard `tools/xmnpu_guard.py:8581-8582,15569-15575` 仍以 B8 plan SHA `97540bcb…` 为 P0-A pinned SHA，plan node ELF token 仍为 `2c789098ea`（`tools/xmnpu_guard.py:13424`）。
2. V2 预期未验证：runner 对 V2 仍用 B8 row0 2048 B expected 比较（`tools/xmnpu_p2_tma_probe_p0a_run.py:130-131,484`），输出不同会记 mismatch/FROZEN，不会伪成功，但不是“跳过比较”；mode 3→6 风险未解除。
3. P0-A ELF 文件名仍用 B8 token，SHA 却不同（`tools/xmnpu_p2_tma_probe_p0a.py:109` + guard layout `tools/xmnpu_guard.py:13424`），plan/ELF 自洽性被破坏。

P1
4. `ab2b_w4b_marked` 仅排除 P0D：`tools/xmnpu_guard.py:15716` 为 `not ab2b_p0d_marked`，未同步排除 P0A/P0B；当前 plan SHA 不同不易触发，但 marker 文本注入可能误入 W4b 分支。
5. P0-D guard 正确：strict `errors=0 waived=12`、`--no-waiver` `errors=12`；P0A strict `errors=0 waived=18`、`--no-waiver` `errors=18`，8 个 `PLAN_AB2B_P0A_*`/`PLAN_AB2B_P0D_B8_*` 为 non-waivable。
6. P0-D runner 比较 4096 B、输出 16384 B（`tools/xmnpu_p2_tma_probe_p0d_b8_run.py:57-63`），rows2..7 不比较；H1 最大读尾 `0x9800`（`tools/xmnpu_p2_tma_probe_p0d_b8.py:113-117,200-210`）。

P2
7. 测试为真实行为覆盖（emit/guard/runner mocked device），P0A/P0D 各 31/31 通过；新测试不依赖主仓 artifacts，可干净运行。guard 全量 214/214 需临时 symlink artifacts（ds 笔记已说明）。
8. runner 安全门齐备：`--run` 必须 `--confirm-window`（`*_run.py:997`/`879`），flock `.devlock`（run script `flock -x`），runner SHA pin `6cccfb7a…`（`REMOTE_RUNNER_SHA256`），boot_id 前后、timeout 30、attempts=1、finally `rm -rf` 仅限 timestamp 前缀、证据目录完整；ADB 仅 push/pull/rm 远端 timestamp 目录，不触系统分区。与 M8N/W3/W4a 基线一致，未发现缺口。
9. P0A V2 expected 语义：比较 2048 B，失败会 FROZEN 并保留证据；不伪造 expected。

## 单窗建议
- 可批准候选：**P0-D-safe**（唯一），条件：lead 明确批准、安全评审通过、健康/boot_id 正常、持锁、超时 30、单次无重试/无变体、异常即停并保留证据。
- 禁止：P0-A V1/V3/V2 设备窗；V2 尤其禁止；P0-D 未批准前不得 `--run`。
- 必须修复：P0-A 改为新 plan（ELF token 由新 SHA 派生、marker `P2-AB2b-P0A`、新 plan SHA、guard 常量与 layout/test 更新）后重新 31/31 + guard 214/214，并复审。
- 依赖：Q93 设计复核已阻断 P0-A；P0-D-safe 可独立进入候选，但不阻塞于 P0-A。

## 声明范围
仅主机只读评审；未触设备、未 push、未改代码；仅新增本笔记并提交。对 ds 修复 commit 需后续复审。