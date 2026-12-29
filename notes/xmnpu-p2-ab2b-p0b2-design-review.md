# P2-AB2b P0-B2 候选 A 设计复核（主机只读）
> 2026-12-29；Qwen 子代理 local-qwen4-p0b2-review；树 `.worktrees/qwen_p0b2_review` 分支 `qwen/p2-ab2b-p0b2-design-review` 基线 `9898eaa`。仅新增本笔记；不触设备/adb/NPU、不改代码/工具/guard/阈值/合同/QA/README/SDK、不 push；不声明授权/设备批准。

## 结论：需修正（合同有 oracle 错误；非阻塞）
P0-B2（B8 ELF+C box2+dispatch=2）本身可行、可判别；但 lead 更严合同「rows0..1==H1 4096B 且 rows2..7 全零=PASS」有**致命 oracle 错误**：P0-B2 复用 B8 ELF/输入，不可能产生 W4b-lite 的 H1 值，该合同即使探针"正确工作"也判 FAIL。须改为以 B8 oracle 比对 row0。

## (a) rows0..1 ≠ H1 4096B（ELF/输入/oracle 三重不一致）
- ELF/内核：P0-B2 复用 B8 ELF `2c789098…`（`tools/xmnpu_p2_tma_probe_p0b.py:60`=`tools/xmnpu_p2_tma_probe_ab2b.py:76-77`），内核 K=**8**（`ab2b.py:84`）、acc=+0.0f、8 轮展开、读 A[0,k]/B[k,:]、仅 store C row0（`ab2b.py:416-428`）。H1 由 **W4b-lite ELF `9bda4e7d…`**（`tools/xmnpu_p2_tma_probe_w4b_lite.py:78`）K=**2**（`:94`）、acc 初值 1.0f、2 轮、C[d,i]=rn(rn(1.0+A[d,0]*B[d,i])+A[d,1]*B[d+1,i])（`:286-288`）定义。
- 输入：P0-B 输入与 B8 逐字节一致 `b1e6cee6…`（`p0b.py:64-65`；A[0,k]=2^k、B[k,i]=(k+1)*B0[i]，`ab2b.py:26-31`）；W4b-lite 输入 `ed132985…`（`w4b_lite.py:79`，sentinel：A[d,k] 仅 k=0,1 非零、B 特殊 lane，`:251-274`）。输入 SHA 不同→输出必不同。
- oracle 范围：B8 expected 仅 row0 2048B `0f858de6…`（`ab2b.py:110`、`p0b.py:66-67`）；H1 expected 4096B `a3521e7e…`（`w4b_lite.py:80,127-129`；P0-D 设备 out[0:4096]=此）。B8 row0 `0f858de6…` ≠ H1 row0 `c208da86…`（`notes/xmnpu-p2-ab2b-p0d-b8-device-result.md:18`）。
- lead 几何「K=2」有误：P0-B2 复用 B8 ELF→**K=8**；「B box8/K=2/dispatch=2」混用 W4b-lite/P0-D 参数。C box2 不改 A/B/内核行计算，只改 C TMA box（`p0b.py:107`）；row0 内容仍由 B8 内核决定（dispatch=2 下 block0 d=0 仍算 B8 row0）。

## (b) rows2..7 全零非安全预期；spill 更可能；clean PASS 极低置信
- dispatch×C box 写行映射**未证**（G3）。P0-B（d=1）已证 C box2 的 tile row1 未初始化/垃圾（row1 全非零含 2 NaN，`notes/xmnpu-p2-ab2b-p0b-result-analysis.md:30-35`）。
- 若 block1→C rows2..3（按 box_rows=2 偏移），其 tile row1 垃圾落 row3→rows2..7 **非零**；故「全零」不成立，`row2_spill` 比「全零」更合理。置信：rows2..7 非零 中-高(~60%)、全零 低(~20%)。
- 但 lead 假设「垃圾 tile row1→row2」可能错位：按 box_rows 偏移垃圾更落 **row3**；row2=block1 tile row0（B8 输入 A[1,:]=0，`ab2b.py:27-29`，若 dispatch 施 A 行偏移则 block1 算得 0）。分类不应绑定具体行。
- clean PASS（rows0..1 精确+rows2..7 全零、tile row1=0）**极低置信**：与 P0-B 已证 tile row1 垃圾矛盾，且「rows0..1==H1」本身不可达。

## (c) 窗口/边界：无分配 OOB/B 重叠，但声明窗被超，风险中
- C 分配 16KiB [0x4000,0x8000)、B 基址 0x8000（`ab2b.py:100-101,108`）。C box2 推断 [0x4000,0x5000)（`p0b.py:80`）；dispatch2 潜在写至 row2/row3（末 0x5800/0x6000），仍在 C 分配内、**不与 B(0x8000) 重叠、无分配 OOB**（几何安全，`notes/xmnpu-p2-tma-f00-f10-window-evidence-matrix.md:28` suggested）。
- 但 ELF 声明窗 [0x4000,0x4800) size 0x800（`p0b.py:79,82`）被 box2(0x1000)/dispatch2(至 0x6000)超出。窗口 size 上限**未证**（G2，`window-evidence-matrix.md:24,35`）；Q89 推断 size 由 box 推导而非窗口字（suggested）。P0-B（d=1，写至 0x5000）rc=0 未 fault（`notes/xmnpu-p2-ab2b-p0b-device-result.md:48`），但 0x5800/0x6000（dispatch2）**未测**。
- 风险等级**中**。建议 guard/笔记显式 fail-closed（写超声明窗即停/FROZEN），或改更保守设计（C box1+dispatch=2=P0-D-safe 几何，已证安全，`notes/xmnpu-p2-ab2b-p0d-b8-device-result.md`）。

## (d) 失败分类/合同歧义与最小修正
- 歧义1（致命）：「rows0..1==H1 4096B」不可达→PASS 永假→判别失效；分类名 `h1_rows01_exact_*` 内嵌此错误。
- 歧义2：「rows0..1 精确」未指明比对对象；row1 在 B8 语义下**无权威 oracle**（`notes/xmnpu-p2-ab2b-p0b-next-design.md:34` 自承「row1 无权威 oracle，用 canary」）。
- NaN row2 误判：NaN≠0→「rows2..7 全零」假→ok=false（fail-closed 正确，不会被误判为成功）；但因歧义1，失败原因会被错标为 rows0..1 mismatch 而非 spill。
- 最小修正：(i) row0(2048B) 比对 **B8 oracle `0f858de6…`**（唯一权威）；(ii) row1 无 oracle→canary/sentinel 判「被写 vs 未写」，不比对 H1；(iii) rows2..7 记录-only，按内容(零/非零/NaN)分类 spill，不预设 row2、不绑定 H1；(iv) NaN/Inf/超窗/rc≠0/timeout→fail-closed FROZEN。

## (e) 设备结果能/不能证明什么
- PASS（修正合同下：row0==B8 oracle、row1 canary 干净、rows2..7 零）：证 dispatch=2 不破坏 block0 row0、dispatch×C box 组合可产干净输出、C box2 在 d=2 下或仅写 rows0..1。**不能证**：C box2「正确」（row1 无 oracle，=0 可能是 block1 算得 0 而非 box2 生效）；C_SETUP/f10 支持 box2（ELF C 窗/f10 未改、未解码）；窗口 size 上限（G2）。
- row2_spill（row0==B8 oracle、rows2..7 非零）：证 dispatch=2 致 C 写超出 rows0..1、dispatch×C box 写多行、C tile row1 未初始化/垃圾（与 P0-B 一致）。**不能证**：C box2 正确；C_SETUP/f10 支持 box2；spill 是否良性（或类 OOB）；窗口上限。
- 两种结果均**不解** C_SETUP/f10 语义（G1/G4）、C box>1 正确性（无权威样本，`window-evidence-matrix.md:33-34`）、dispatch×box 泛化（G3）；候选 D（只读 dump MIBoxTmaLsArgs/f10）仍是根因路径（`next-design.md:44-45`）。

## 对 lead 合同的具体最小建议
1. 弃用「rows0..1==H1 4096B」；row0 比对 B8 oracle `0f858de6…`(2048B)。2. row1 用 canary/sentinel（需新 plan/合同，标"需 lead 批准"），不比对 H1。3. rows2..7 记录-only、按内容分类 spill、不预设 row2/H1。4. guard/笔记显式 fail-closed（超声明窗/NaN/Inf/rc≠0/timeout→FROZEN），记录窗口 size 上限未证(G2)。5. 若可接受放弃 C box2 判别，改用 P0-D-safe 几何（C box1+dispatch=2，已证）作生产替代（候选 C，`next-design.md:41-42`）。

## 未解/不可声称项
未触设备/未跑 adb/NPU/未改代码/未 push，仅新增本笔记；不预测设备结果当事实；dispatch×C box 写行映射、窗口 size 上限、C_SETUP/f10 语义、C box>1 正确性、row1 oracle 均**未证/不可声称**；不声明显式授权/设备批准，P0-B2 设备单窗需 lead 批准+ds 子代理执行（§2 红线、持锁/timeout/单窗/异常即停 FROZEN）。