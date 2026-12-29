# P2-AB2b-W4bLite 单窗前安全/语义评审（beam，主机离线）

## 结论（三态）
- **有条件批准**单窗：H1 下几何在界、无 OOB；但 device-run 前须 Q90 不推翻 Q89 窗口基址结论且严格按 runner fail-closed 条件执行；P0-B 建议先于本窗。

## 复核证据/命令
- `git show 97b3b39`：5 文件 +3920/-4；guard diff 仅新增合同/SHA/waiver，旧合同/SHA/waiver 不变（4 行共享分支）。
- 测试：`tools/test_xmnpu_p2_tma_probe_w4b_lite.py` → 39/39 OK（geometry/predictions/plan/ELF/contracts/guard/runner pins/分类负例）。
- emit/check：`--emit` 确定性；`--check` → GUARD PASS waived=12；`--no-waiver` → FAIL 12。
- runner：`--check` → PRECHECK PASS；`--dry-run` → 完整 pins/命令/脚本，零设备。
- ELF SHA `9bda4e7d…`/2696B 独立（非 W2 `1b34824c`/M8N `2c789098`）；plan `258df66f…`/1012B；input `ed132985…`/32768B；expected `a3521e7e…`/4096B。

## 问题分级
- P0：无主机侧阻塞单窗的安全缺陷。
- P1：(1) 默认 art 目录未提交，干净 checkout 的 dry-run 测试失败（需先 `--emit`）；建议提交最小夹具或改测试。 (2) Q90 未返回，窗口基址=基址仍为 [推断]；若被推翻需重评 OOB。
- P2：(1) 行2..7 未定义，仅比较 `out[0:4096]`。 (2) 新增 waived=12 需同步计数。 (3) 几何自检中 B tensor end 0xC000 为虚拟基址范围（TMA 流式 2 行），仅一致性检查。

## 地址/窗口风险分析
- 设备 SRAM 窗口（shared 0x20000）：A `[0,0x800)`、C `[0x4000,0x4800)`、B `[0x8000,0x9000)`；非 host ab 偏移。host ab=32768B：`subbuf a=ab[0:16384]`、`subbuf b=ab[16384:32768]`（B 8 行）。
- H1：block d 读 B 行 d..d+1；dispatch=2 → 最大行 2 < 8；box2 足迹 0x1000，kernel 读 `0x8000`/`0x8800`（各 0x800）止于 `0x9000`，不触 `0x9000+`。
- 18 假设均为 oracle 解释，不改 ELF/plan；设备执行固定读 `0x8000`/`0x8800`，TMA 按 block 取行，最大 host 行≤3（step 变体）<8，无 host OOB。
- Q89 支持窗口低32=基址（0x8000）；box2 在 Probe-A 已验证；B f00=0x10/A f00=0x1b010/C f10=0x1006 未改，避开未解 C box>1。

## 结果判读
- `h1_exact`：dispatch=2/K=2 偏移与两步舍入成立。
- `hyp_<name>`：精确命中某机制；FROZEN，不重试，离线扩探。
- `row_mismatch`/`zero_row`/`garbage_or_nan`/`short_output`/`missing_row`/`oob_hang`：FROZEN；超时/挂死立即停。
- 行2..7 未定义，不得作通过依据。

## 前置条件与依赖
- 必须：设备健康（adb/su id/boot_id=pin `26dedf3e…`）、无并发设备任务、持 `.devlock`、timeout 30、attempts=1、`--run`+`--confirm-window`、单窗、异常即停、health before/after+transition、仅清本轮目录、证据落盘。
- 依赖：Q90 返回前不 device-run（软门）；P0-B 建议先跑（推荐顺序 P0-B→P0-D）；P0-D 离线准备可与 P0-B 并行。
- 不需改 plan/窗/几何；若 Q90 推翻 base 结论或需读第 3 行，再评估扩窗/box3。

---
_主机离线评审；未触设备、未改代码、未 push。_