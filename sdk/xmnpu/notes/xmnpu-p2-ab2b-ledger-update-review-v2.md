# Q97 复核：Q96 AB2b 探针台账更新（notes/xmnpu-ab2b-probe-ledger.md @10ba5d3）

复核者 local-qwen4-ledger-v2（主机只读离线；不触设备/不改代码/不 push）。基线 10ba5d3（Q96）；main HEAD 82d8120/R133，10ba5d3 不在 main。

## 结论
**可集成**（无 P0 事实/安全错误）。建议先修 P1-1 状态标签（修正文本见下），P2 三项可随集成一并处理。V1 FAIL 未被写成 PASS；P0-D PASS 未夸大为生产/M2/验收；V3 未执行、V2 deferred、P0-B/原 W4b-lite 暂缓；Q95 未被过度解读为"窗口语义已解"。

## 问题表
| 级 | file:line | 问题 | 依据 | 建议修正 |
|---|---|---|---|---|
| P1 | ledger:287,295,301,314 | §9 引言/§9.2 标题/§9.2 Q95 条/§9.4 标题把 Q93/Q94/beam/Q95 标为"未 lead 复核" | lead 已复核 3ade897/a883185/5c5d4cc+670ff62/54bfb28（任务口径）；"未入 main"仍正确 | "未 lead 复核"→"已 lead 复核（2026-12-29）、仍未入 main"；§9.2 标题默认注改"Q93/Q94/beam/Q95 已 lead 复核"；§9 引言四态定义改"lead 复核状态逐条注明" |
| P2 | ledger:299 | Q94 笔记"39 行" | `git show a883185:notes/xmnpu-p2-ab2b-p0d-window-audit.md` 实为 40 行 | 改"40 行" |
| P2 | ledger:308,329 | V3"pending（待 lead/beam 复审后另批）"过期 | beam 2fad531(12:14)/bc9ab5e(12:16) 明确"V3 暂不批准"（位域未解前不批） | 改"V3 暂不批准（beam 复审建议；lead 批准仍需）" |
| P2 | ledger:323 | Q95 dump 建议缺限定 | bc9ab5e：现有 runner 无可审计 TMA/MIBoxTmaLsArgs dump 接口，不建议设备 dump 为默认下一步 | 加按语"当前无审计 dump 接口，需先扩 runner；非默认下一步" |

## 核实通过（摘要）
- **P0-D-safe**（§1.9/§9.1）：ts `20261229_120000`、exit0、attempts1、retry/variant_switch=false、classification=h1_exact、out full `99208cc8…`、out[0:4096] `a3521e7e…`==expected、row0 `c208da86…`、rows2..7 零 `e5a00aa9…`、Path C max_abs=0/ULP=0、boot_id `26dedf3e…` 不变、cleanup ok、runner `6cccfb7a…`/179896B/RUNNER_SHA_VERIFIED=1、evidence 8 文件+manifest 13 项、产物 6 文件 SHA 全合——与 result.json+证据+Q94 审计+P0-D 笔记一致。
- **P0-A V1**（§1.10/§9.1）：FAIL、garbage_or_nan、failed_at=compare、exit1、row0 `87cf8dd7…`≠expected `0f858de6…`、nan20/inf5/nonzero512、rows1..7 零、FROZEN `c5eb038d…`、cleanup REMOTE_GONE、ELF 3168B `71789d7c…`、plan `20c0c45d…`/1032B 主仓无产物——与 result.json+FROZEN+V1 笔记一致；word49 标签"B f00 (bits17:16 etc. role/type encoding)"确在 result.json。
- §2 SHA 表新增行、§3 第 2 条（dispatch=2×B box8×K=2 经 P0-D-safe PASS 证）/第 8 条（窗口字）、§5 Q96 追加、§8.2/§8.3/§8.5 注、§9.3 窗口表、§9.4 证据分级（lo32=基址[推断]、hi32[未知]、硬件窗 size[未知]）、§9.5——均与源笔记/证据一致，无新旧数冲突，无误导"device NOT RUN"（ab2b_b8 stale 字符串已如实标注为元数据过期），审计/归档路径全对。
- 源提交 3ade897/a883185/5c5d4cc/670ff62/cdb404b/891500d/2e83137/bf3818d/40d7849/2fad531/bc9ab5e/54bfb28 均存在且 NOT in main（merge-base 核验）；分支名/基线/提交时间核对一致。40d7849/bf3818d 未被台账引用（非错误，可补作 §1.10 出处）。

## 未决边界（不变）
硬件窗口 size 上限未知（P0-B/C 溢出关键）；hi32 角色 tag 位级语义、A 窗 lo32=0x1b、MIBoxTmaLsArgs E–L 映射、f00/f10 低字段语义未解；C8/C box>1 blocked；lo32=基址仍[推断]；P0-D-safe PASS 仅证特定几何（B box8/K=2/dispatch=2），非生产化。