# P2-AB2b dispatch=4/K=2 生产替代路径复核（Q110，主机只读）
> 2026-12-29；本地 Qwen 子代理，主机只读/离线；不触设备/adb/NPU、不改代码/工具/guard/阈值/文档/QA/README、不 push；仅新增本笔记。基线 `3995580`（含 Q109）；复核 Q109 `notes/xmnpu-p2-ab2b-prod-alt-dispatch4.md`。

## 结论：Q109 第 2–6 项成立；第 1 项（M8N 口径）需纠正；"中风险/有限价值/无硬阻断"成立
- Q109 的 A/B/C 边界、oracle、dispatch plan-only、生产价值评估均与代码/证据一致；唯一实质错误是第 18 行称 M8N"已证生产默认（Q105）"——Q105 实际结论相反。

## 1) M8N 口径（需纠正）
- Q105（main `ae40a12`，`notes/xmnpu-p2-ab2b-m8n-production-gap.md` §1/§3/§5）：M8N 目前**探针专用**——生成器/plan/guard 合同/测试已入 main，但无 IR 节点/lowering/CLI opt-in，不能作生产内核；Q105 仅支持 M8N 作 AB2 f32 固定几何（M=8,K=8,N=512）的 **opt-in 生产替代候选**（全 8 行 bit-exact 单窗+dispatch=1 避开未解语义），不支持其作"AB2 全解"/通用 GEMM/Gate M2；通用 GEMM 生产默认仍 **Route A**（MatMul→1×1 conv f16）。最小接入路径=Q105 §3（IR op `gemm_f32_m8k8_ab2b`+lowering+CLI `--gemm-backend`），M1 闭合/M2 未开始。
- M8N 设备证据 `notes/xmnpu-p2-ab2b-m8n.md:4`：唯一真机单窗 PASS 16384/16384 bit-exact（8 节点×dispatch=1×K=8、共享 B box8）→ 已设备验证但探针专用、非生产默认。旧笔记（ledger:235/237、field-hypotheses:11 等）泛称"生产默认 M8N"，Q105（最新）已收紧口径；且 Q105 文件**不在本工作树基线**（`ae40a12` 非 `3995580` 祖先），Q109 引用指向基线外笔记。
- **正确口径**：M8N=已设备验证（单窗 bit-exact）的探针专用/opt-in 生产替代候选，非当前生产默认；生产接入需 Q105 §3 最小路径（M2 未开始）；通用 GEMM 默认 Route A。Q109:18 应把"已证生产默认"改为"已设备验证的 opt-in 生产替代候选（探针专用，未接 IR/lowering/CLI）"。

## 2) A 窗（成立）
- 声明 A 窗 [0,0x800)=1 行（0x800=2048B）✓ `tools/xmnpu_p2_tma_probe_w4b_lite.py:107-108`；A 读 A[d,0]/A[d,1] 同一行 d（K=2 不读 A[d+1]）✓ body `:178-207`（k=0 读 A[d,0]+B[d]、k=1 读 A[d,1]+B[d+1]）、H1 `:241-242`；dispatch=4 最大 A 行=dispatch-1=3 ✓（非 (dispatch-1)+(K-1)=4，该式属 B `:437`）；A 行0..3 在 A subbuf 0..0x4000/8 行 tensor 内 ✓（`:120` A_BYTES=16384、`:151` subbuf a ab 0 16384、A_TENSOR_ROWS=8）。P0-D dispatch=2 已读 A 行1 且 rows0..1 PASS ✓ `notes/xmnpu-p2-ab2b-p0d-b8-device-result.md`（ts 20261229_120000，out[0:4096] SHA a3521e7e 逐字节一致）→"声明窗非硬读界"推断成立（经验锚点）。小注："A 行1 偏移 0x800"属 VMEM 寻址推断（证据未完全钉死窗相对 vs tensor 相对），不影响安全结论（最大 A 行 3<8）。

## 3) B/C 边界（成立）
- 最大 B 消费行=(4-1)+(2-1)=4（d=3→B[4]）✓ 公式 `w4b_lite.py:437`/`tools/xmnpu_p2_tma_probe_p0d_b8.py:112-113`；P0-D B box8 窗 [0x8000,0xC000) ✓ `p0d_b8.py:96`，最坏读末=0x8000+4*0x800+0x800=0xA800<0xC000 ✓（`:114-115` 公式外推，dispatch=2 给 0x9800）→ **B 无风险**。C 块0..3 写行0..3→[0x4000,0x6000)，最坏写末 0x6000 ✓；超声明 C 窗 [0x4000,0x4800) 达 0x1800 ✓（0x6000-0x4800）；<C 分配末 0x8000、不碰 B(0x8000) ✓（Q108 `notes/xmnpu-p2-ab2b-cwindow-risk-audit.md:23`、Q106 `notes/xmnpu-p2-ab2b-p0b2-design-review.md:20`：C 分配 [0x4000,0x8000)/B 基址 0x8000 无重叠）。Q109 正确纠正任务早先 0x5800/超 0x1000（少算 1 行：dispatch=4 有 4 块→行0..3 末 0x6000）。G3（K=2 d=2/3）未证 ✓（K=2 ELF 9bda4e7d 仅证至 d=1；W4a d=8 为 K=1 异 ELF 1b34824c，不能直接外推；G3=dispatch×box 泛化 `notes/xmnpu-p2-ab2b-completion-gap-plan.md:17,29`）。精度注："0x5000 无 fault"出自 P0-B（C box2，rc=0 无 fault 但 row1 NaN，`notes/xmnpu-p2-ab2b-p0b-device-result.md:47-48`）；rows0..1 正确性锚点是 P0-D（逐字节一致）；0x5800/0x6000（行2..3）fault 与正确性均未测→G2 未证成立。

## 4) dispatch plan-only（成立）
- W3(d=2)/W4a(d=8) 共享 ELF 1b34824c ✓ `tools/xmnpu_guard.py:905-906`；W4a 逐字节复用 W2 ELF 仅改 dispatch ✓ `tools/xmnpu_p2_tma_probe_w4a.py:53,90`；P0-D 复用 W4b ELF 9bda4e7d 仅 plan 改 B box2→8 ✓ `p0d_b8.py:2,9-11,66`；W4b body 经硬件块索引读 A[d,k]/B[d+k]、无 dispatch 常量 ✓ `w4b_lite.py:178-207` → 同一 ELF 可 launch dispatch=4、无需新 ELF，waiver=12 不变 ✓ `guard.py:878`。但工具/guard/oracle 硬编码 dispatch=2 且只比 rows0..1 ✓（`w4b_lite.py:95,431-434,467,1257,1269`；`guard.py:8565,14268`；P0D `guard.py:8684,13648`）→ 需新探针变体+新 guard 合同+oracle 扩展，**非纯 plan edit**、无需新 ELF/waiver。Q109 准确。

## 5) oracle（成立）
- H1 `C[d,i]=rn(rn(1+A[d,0]*B[d,i])+A[d,1]*B[d+1,i])` ✓ `w4b_lite.py:241-242`、`simulate_probe_w4b:669-685`（acc=1.0、k∈(0,1) 两步舍入无 FMA）。d=0..3 需 B[4]/A 行0..3 ✓：`_predict_row(name,d):772` 已参数化 d（d=3→B[4]）；B 8 行 ✓ `:625`（W4B_ROWS=8）；A 行0..3 存在 ✓ `:253-256,642-644`（W4B_A0_D/A1_D d∈range(8)）。输入 `ed132985`（32768B，A/B 8 行）足够 ✓ `:79,124`（A 行0..7+B 行0..7 全在，d=0..3 需 A0..3/B0..4）。expected 8192B+rows4..7 sentinel 是最小扩展 ✓（现 EXPECTED_BYTES=4096/COMPARE_ROWS=(0,1)/UNDEFINED_ROWS=2..7，`:126,129`）；`simulate_probe_w4b` 仅 rows0..1 ✓（`:669-685` 循环 COMPARE_ROWS）。→ oracle 用现有输入可预测 rows0..3（无需新输入），但需改代码（oracle 循环/expected/compare 范围），非 plan-only。Q109 准确。

## 6) 生产价值/结论（成立）
- dispatch=4/K=2 非 M8N 替代 ✓（M8N K=8/8 节点；本候选 K=2/单节点 4 行）。"两节点覆盖 8 行"不成立 ✓：节点2（行4..7）需 B 行4..8→B 行8 越窗/越 tensor（B 仅 8 行），且需改 A subbuf 偏移（节点 subbuf，类 M8N 逐节点 subbuf），且 K=2≠K=8——Q109 三点均捕获。"中风险/有限价值/无硬阻断"成立 ✓：无硬阻断（A 行0..3<8、B 读末 0xA800<0xC000、C 写末 0x6000<C 分配 0x8000 不碰 B）；风险是 G2（窗 size 上限，0x5800/0x6000 未测）与 G3（d=2,3 写映射/偏移外推），属未证风险需 fail-closed guard+lead 批准，非硬阻断；有限价值（K=2、4 行、非 M8N 替代、非通用 GEMM）。定位：作 **P0-B2' 失败后备选机制探针**合理（验 G3 dispatch 偏移泛化 d=2,3，G3 为"AB2b 全解"必须项 `completion-gap-plan.md:29`），但生产价值有限、不应声称生产 M8N 路径；M8N 仍为生产替代候选（opt-in）、通用 GEMM 默认 Route A，均不被本候选替代。

## 对 Q109 的最小修正建议
- 唯一实质修正：第 18 行 M8N 口径——把"已证生产默认（Q105）"改为"已设备验证（单窗 16384B bit-exact）的探针专用/opt-in 生产替代候选，未接 IR/lowering/CLI、非当前生产默认；通用 GEMM 默认仍 Route A（Q105 `ae40a12` §1/§3/§5）"；并注明 Q105 文件不在本基线。可选精度：第 12 行注明 P0-B row1 NaN（rows0..1 正确性锚点是 P0-D 逐字节一致）；第 10 行"A 行1 偏移 0x800"属寻址推断（证据未完全钉死），不影响安全结论。其余第 2–6 项无需修正。

## 后续探针建议
- 建议列为 **P0-B2' 失败后备选**（非当前优先）：若排程，需新探针变体（dispatch=4）+新 guard 合同（dispatch=[4,1,1]、non-waivable）+oracle 扩展（rows0..3/expected 8192B/rows4..7 sentinel）+guard 静态断言最坏 C 写末 0x6000≤C 分配末 0x8000（fail-closed，声明窗超出记 KNOWN RISK/G2 未证）+设备单窗需 lead 批准+ds 子代理（持锁/timeout 30/boot_id/runner SHA/健康/清理，异常即停 FROZEN 不重试）；复用 ELF 9bda4e7d（无新 ELF/waiver）。本复核未触设备/未跑 adb/NPU/未改代码/未 push，仅新增本笔记；未修改 Q109 笔记及其他文件。