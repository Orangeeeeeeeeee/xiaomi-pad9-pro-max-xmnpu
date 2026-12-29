# P2-AB2b-Dispatch4 探针实现复核（Q130，主机只读）

> 复核对象 `42b641f`（beam/p2-ab2b-dispatch4-probe，62243c9 之上）；本工作树基线 `968980c`。主机只读/离线；不触设备/adb/NPU、不改代码/探针/测试/guard/plan/阈值/现有文档/SDK、不 push；仅新增本笔记。

## 结论
**可进设备前准备**（plan-only 静态探针、无设备触达、静态 fail-closed）；待修项均非阻断（建议修）；**无 blocker**。

## 逐项证据（文件:行）
- **a 合同/plan**：`D4_CONTRACT_NAME=tma_probe_ab2b_dispatch4_f32_plan` 唯一（dispatch4.py:71/1054/1165/1174，contract_uniqueness plan_sha→contract）；dispatch=4（:95）、K=2、A/B/C box 行=[1,8,1]（任务记 [4,1,1] 不对应代码字段）；复用 ELF `9bda4e7d`（guard.py:8660 `ELF_SHA=AB2B_W4B_ELF_SHA256`，无新 ELF）；input `ed132985`/expected `7dc64e4a`/plan `937eaa3b` pinned。**独立复算**（numpy float32 两步/acc=1.0，不导入模块）：input/expected/rows0..1 SHA 全命中 pinned，rows0..1==`a3521e7e`==W4b。rows0..3 oracle=H1 外推 d=2,3；rows4..7 sentinel `0x55`。
- **b 几何/安全**：A rows0..3；B 最大消费行 (4-1)+(2-1)=4，读末 `0xA800`<`0xC000`（:435/995/1015）；C 写末 `0x6000`<alloc `0x8000`，声明窗 [0x4000,0x4800) 超 `0x1800` KNOWN RISK（note:5）；无 dispatch8/多轮途径（D4_DISPATCH=4 固定）；不触设备。
- **c 分类/ok/FROZEN**：`classify_output`（:1682-1777）显式优先级 oob_hang→short_output→garbage_or_nan→rows01_mismatch→no_extra_rows→**rows23_mismatch(G3 否证，:1759)**→dispatch_rows_ok→sentinel_mismatch；G3 否证为显式分支、未归泛 fail-closed、未误标 ok；rows23_mismatch 触发 FROZEN（安全默认，note:7）；production_ready=false（note:10 断言，工具无显式字段，由 plan-only/Device NOT RUN 支撑）；attempts=1/no retry/FROZEN 保留（result matrix :340-365）。
- **d guard**：新合同 marker `AB2B_DISPATCH4_MARKER`（guard.py:8657）+plan-SHA 钉扎（:8658/15009-15018）；8 个 non-waivable 码声明（:1887-1894）但仅 `PLAN_AB2B_DISPATCH4_SHA` 发射（:15012），余 7 码 dead（args/TMA/buffer/launch/layout 由 plan-SHA 间接覆盖、ELF SHA 由 W4b 合同覆盖）；旧合同/PIN **零删除**（guard diff 0 deletions）；strict waived=12、--no-waiver FAIL 12（test:151 通过）；硬编码 d=2 检查点 note:9 称已覆盖。
- **e 测试**：**12/12 通过**（独立运行于工作区临时目录，mlvenv）；TestD4Contract 8 + TestD4Determinism 2 + TestD4Classification 2（:190 覆盖全 8 分支、:230 rows23 记录行）；无假阳性/跳过。
- **f note/文案**：note@42b641f（10L）已按 Q129 修正——B box8 来源 P0-D（:4）、rows2..3=G3 假设/探针=假设检验（:6）、dispatch=4 [推断] 直到设备窗（:8）、P0-B 窗口 n=1/0x800 不外推 0x1800/G2（:8）、分类显式+FROZEN（:7）、guard 新合同/旧不变/waiver=12（:9）、production_ready=false/不能证 C box2/M8N/8行/f10/dispatch8 禁止（:10）。

## 必须修
无。

## 建议修（非阻断）
1. 静态 `D4_CLASSIFICATIONS` 词表（:318-320 no_extra_write/box2_spill/zero_row/missing_row）与运行时分类名（no_extra_rows/rows23_mismatch/dispatch_rows_ok/sentinel_mismatch）不一致，宜同步或注明运行时为准。
2. guard 8 码仅 SHA 发射、余 7 码 dead，宜发射或移除/注明由 plan-SHA 覆盖。
3. 主工具体内陈旧 dispatch=2/rows0..1/4096B 文案（docstring:2、semantics:1109-1116、argparse:1590 等）42b641f 仍未修（diff 0 删除）；note 已正确，代码文案宜清理。
4. production_ready 宜设为显式 meta 字段而非仅 note 断言。

## 可接受
rows2..3 oracle 为 G3 假设（探针=假设检验，note 已明示）；7 dead guard 码由 plan-SHA/W4b 合同间接覆盖，实际强制 adequate。

## blocker
无。

## 与 Q129 核对
Q129 各项修正均已落实：rows2..3=G3 假设（note:6）、rows23_mismatch 显式分支（:1759）、dispatch4 标[推断]（note:8）、B box8 来源 P0-D（note:4）、窗口 P0-B n=1/0x800 不外推（note:8）、waiver=12 文档（note:9）、硬编码 d=2 检查点（note:9）。