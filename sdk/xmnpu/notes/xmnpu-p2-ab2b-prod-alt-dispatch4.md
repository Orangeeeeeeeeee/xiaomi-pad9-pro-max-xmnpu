# P2-AB2b 生产替代路径 dispatch=4/K=2/C box1 评估（Q109）

> 2026-12-29；主机只读；基线 `a5b0bca`（含 Q108）；不触设备/adb/NPU、不改代码/工具/guard/阈值/文档/QA/README、不 push；仅新增本笔记。候选：复用 W4b-lite/P0-D-safe ELF `9bda4e7d…`（K=2/acc=1.0/H1），plan dispatch=2→4、C box1 不变，单节点产 rows0..3。

## 结论：机制可行（dispatch 为 plan/launch 级、无需新 ELF），但非"纯 plan 改动"；中风险、生产价值有限
- dispatch 不在 ELF：W3(d=2)/W4a(d=8) 共享 ELF `1b34824c`（`tools/xmnpu_guard.py:906`）；W4a 逐字节复用 W2 ELF 仅改 dispatch（`tools/xmnpu_p2_tma_probe_w4a.py:53` `W4A_ELF_SHA256=W2.W2_ELF_SHA256`、`:90` `W4A_DISPATCH=8`）；P0-D 复用 W4b ELF `9bda4e7d` 仅 plan 改 B box2→8（`tools/xmnpu_p2_tma_probe_p0d_b8.py:2,9-11,66`）。W4b-lite body（`tools/xmnpu_p2_tma_probe_w4b_lite.py:178-207`）经硬件块索引读 A[d,k]/B[d+k]，body 无 dispatch 常量 → 同一 ELF 可 launch dispatch=4，**无需新 ELF**；waiver=12 随 ELF 策略不变。
- 但工具/guard/oracle 硬编码 dispatch=2 且只比 rows0..1：`w4b_lite.py:95`（`W4B_DISPATCH=2`）、`:431-434,467`（自检）、`:1257,1269`（meta/parse 需 dispatch==2）；`xmnpu_guard.py:8565`（`AB2B_W4B_DISPATCH=2`）、`:14268`（`dispatch!=[2,1,1]` fail）、P0D `:8684,13648`。→ 需新探针变体+新 guard 合同+oracle 扩展，**非纯 plan edit**；无需新 ELF/waiver。

## (b) 边界：A 不越窗（任务顾虑系误读）；B 窗内；C 物理安全但声明窗超+G3 未证
- A：块 d 仅读 A 行 d（列 0,1）。H1 `C[d,i]=rn(rn(1+A[d,0]*B[d,i])+A[d,1]*B[d+1,i])`（`w4b_lite.py:241-242`），A[d,k]=行 d 列 k（`:251,681`）。dispatch=4 最大 A 行=`dispatch-1`=3（**非**任务式 `(dispatch-1)+(K-1)=4`，该式属 B）。A 行0..3 在 8 行 tensor/16384B subbuf 内（`:120,151`）。声明 A 窗 `[0,0x800)`=1 行（`:107-108`；0x800=2048B=1 行，**非 4 行**）。行1..3 超声明窗，但 dispatch=2 已读 A 行1（偏移 0x800，出 `[0,0x800)`）且 P0-D PASS → 声明窗非硬读界。**A 不越窗，非阻断**。
- B：最大 B 消费行=`(dispatch-1)+(K-1)`=4。P0-D box8 窗 `[0x8000,0xC000)`（`p0d_b8.py:96`），最坏读末=`0x8000+4*0x800+0x800`=0xA800<0xC000，在声明窗+分配内（`p0d_b8.py:112-115` 式外推）。**B 无风险**。
- C：块0..3 写 C 行0..3 → `[0x4000,0x6000)`，最坏写末 0x6000（任务 0x5800/超 0x1000 少算 1 行；实超声明窗 `[0x4000,0x4800)` 达 0x1800）。<C 分配末 0x8000、不碰 B（0x8000）（Q108 几何；`w4b_lite.py:109-110,122,153`）。**物理安全**；但声明窗超 0x1800 未测（P0-B 仅证 0x5000 无 fault，n=1/dispatch=1），G2 未证；G3（块2,3 写行2,3）对 K=2 ELF 未证（W4a d=8/box1/K=1 全 8 行但异 ELF `1b34824c`）。**中风险**。

## (c) oracle：rows0..3 可得，需小扩展
- `simulate_probe_w4b` 仅产 rows0,1（4096B，expected `a3521e7e`；`w4b_lite.py:669-685`，`COMPARE_ROWS=(0,1)` `:126`，`EXPECTED_BYTES=4096` `:129`）。公开公式对 d=0..3 可用（d=3 需 B[4]，B 有 8 行 `:625`；A 行0..3 存在 `:253-256,642-644`）。`_predict_row(name,d)` 已参数化 d（`:772`）。输入 `ed132985`（32768B，A/B 行0..7）不变且足。→ oracle 循环扩至 d=0..3（expected 8192B），rows4..7 留 sentinel/undefined。**可得但需改代码（oracle/expected/compare 范围），非 plan-only**。

## (d) 生产价值：有限，非 M8N 替代
- 本候选为 K=2 机制探针（dispatch 偏移泛化 G3 + K=2 舍入），非 M8N（K=8）。M8N（8 节点×dispatch=1×K=8、共享 B，单窗 16384B bit-exact）为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI、非当前生产默认；通用 GEMM 默认仍 Route A；Q105 `ae40a12` §1/§3/§5，Q110 复核纠正），不被本候选替代。
- "两节点覆盖 M8N 8 行"不成立：节点2 需 A 行4..7（需改 A subbuf 偏移，类 M8N 逐节点 subbuf）但 B 行4..8 → B 行8 越窗/越 tensor（B 仅 8 行）；且 K=2≠K=8。
- 与 C box2 路线（P0-B2'，测 G4/C_SETUP）比：dispatch=4 测 G3（dispatch×box 泛化），缺口不同。作 P0-B2' 失败后 next probe 价值：可验 dispatch 偏移泛化（d=2,3），但生产价值有限（K=2、单节点 4 行），**不应声称生产 M8N 路径**。

## 阻断点/最小合同（若建议后续探针）
- 无硬阻断。前置：(1) 新探针变体（dispatch=4）+新 guard 合同（dispatch=[4,1,1]、non-waivable 码），复用 ELF `9bda4e7d`（无新 ELF/waiver 数变）；(2) oracle 扩 rows0..3（expected 8192B）、rows4..7 sentinel；(3) guard 静态断言最坏 C 写末 0x6000 ≤ C 分配末 0x8000（fail-closed），声明窗超标 KNOWN RISK（G2 未证）；(4) fault/timeout/长度≠16384/rows0..3 含 NaN/Inf → fail-closed FROZEN 不重试；(5) 设备单窗需 lead 批准+ds 子代理，持锁/timeout 30/boot_id/runner SHA/健康/清理。
- G3 未证：块2,3 的 C 写行映射（行2,3）与 A/B dispatch 偏移（d=2,3）均外推（K=2 ELF 仅证至 d=1）；W4a d=8 证据为 K=1 异 ELF，不能直接外推。

## 不能声称项
未触设备/未跑 adb/NPU/未改代码/未 push，仅新增本笔记；dispatch=4 设备行为、G3（d=2,3 写映射/偏移）、G2（窗 size 上限）、C box>1、rows2..3 正确性均未证/不可声称；不预测设备结果当事实；不声称生产可用/M8N 替代/Gate M2；不声明显式授权/设备批准。