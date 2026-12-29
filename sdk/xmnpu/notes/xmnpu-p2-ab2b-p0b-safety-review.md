# P2-AB2b-P0B C box2 plan-only：独立安全/语义评审

结论：**有条件批准单窗**（仅 Q90 独立复核完成且 lead 明确批准后；本评审不触设备）。

复核证据：
- worktree `beam/p2-ab2b-p0b-review` @ `e6aa867`；`git show e6aa867` 为 5 文件 +3076/-2。
- 相对 B8 仅 C TMA `512,1,1→512,2,1`；ELF/input/expected SHA 与 B8 完全一致：`2c789098…`/`b1e6cee6…`/`0f858de6…`；plan 1072B `610d21f8…`。
- `--emit/--check` 通过；guard strict `PASS waived=18`，`--no-waiver` `FAIL 18`；P0-B 测试 `38/38`；guard 全量 `214/214`（主仓夹具 symlink 复核）。
- Q88 `505f8d7` + Q89 `ea5fb7c`：f10 bits3:1=setup 模式；窗口低 32 位强推断为基址；库内无 C box>1 模板/patch。

P0/P1/P2：
- P0：Q90 未完成，不执行；ELF C 立即数仍 `[0x4000,0x4800)`，推断 C box2 结束 `0x5000`。若低 32 位是基址，写入仍在 c 缓冲（基址 `0x4000`，大小 `0x4000`）且低于 B 基址 `0x8000`；若其编码大小/限制，则存在越界风险。执行前必须由 Q90 确认。
- P1：worktree guard/registry 失败仅因 gitignored 夹具缺失，非代码缺陷（symlink 主仓夹具后 214/214 通过）。
- P1：合同只比较 row0；rows1..7 非零会被 runner 冻结，但可能是 box2 写入证据，需预先按矩阵解释，不能直接当失败。
- P2：产物 gitignored；上机前重新 `--emit` 并比对 SHA；runner 钉 boot_id/runner SHA/锁/timeout 30/单次/FROZEN。

风险/前置：
- C_SETUP/f10 仍 `0x1006`，硬件可能仍按 box1；rows1..7 全零仅说明 plan-only 未改变 C_SETUP，不证明 box2。
- 若硬件按 box2，row1 可能非零；仍需确认不污染 B（基址 `0x8000`）与 c 缓冲边界（`0x8000`）。
- 停线：rc≠0/timeout、row0 mismatch、rows1..7 非零、健康/boot_id 异常、任何 OOB/挂起。

结果矩阵：
| 观测 | 判定 |
|---|---|
| row0 exact + rows1..7 全零 | plan-only 未改变 C_SETUP；不是 box2 成功；继续 Q89/Q90/样本 |
| row0 exact + rows1..7 有非零 | 可能 box2 写入或越合同；冻结并离线比对 oracle |
| row0 mismatch | plan/ELF 不一致或 C_SETUP 不支持；冻结 |
| rc≠0/timeout/挂起 | C_SETUP/窗口不支持；冻结并停 |
| health/boot_id 异常 | 停止真机，离线分析 |

依赖：Q90 独立复核；其后可执行 P0-B 单窗。P0-C/P0-A/P0-D 后续；P0-B 不应修改 C_SETUP/f10/window。