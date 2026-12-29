# P2-AB2b P0-B2' 设计复核（主机只读）
> 2026-12-29；Qwen 子代理 local-qwen4-p0b2-prime-review；树 `.worktrees/qwen_p0b2_prime_review` 分支 `qwen/p2-ab2b-p0b2-prime-review` 基线 `fce7165`（含 Q106）。仅新增本笔记；不触设备/adb/NPU、不改代码/工具/guard/阈值/合同/QA/README/SDK、不 push；不声明授权/设备批准。

## 结论：支持（设计基本可行且可判别），无硬阻塞；合同/ok/guard 需最小修正，若干项不可声称
P0-B2' = W4b-lite/P0-D-safe 基线（ELF `9bda4e7d…`、K=2/acc=1.0/H1、input `ed132985…`、expected `a3521e7e…` 4096B、A box1、B box8、C 窗 [0x4000,0x4800)、C f10 0x1006、dispatch=2）+ C box1→box2（plan-only）+ C 缓冲 zero→out(0x55)。相对原 P0-B（B8 ELF K=8），ELF/输入/oracle 三重不一致与 B 越界风险已消除。

## (a) ELF/K/acc/H1 与 B 读安全：成立
- W4b-lite ELF 确为 K=2/acc=1.0/H1：`tools/xmnpu_p2_tma_probe_w4b_lite.py:78`(ELF 9bda4e7d)、`:80`(expected a3521e7e 4096B)、`:94`(W4B_K=2)、`:176`(acc 初值 movi_v(1,0x3F800000)=1.0f)、`:241-242`(H1: C[d,i]=rn(rn(1.0+A[d,0]*B[d,i])+A[d,1]*B[d+1,i]))。
- P0-D-safe 已证 H1 rows0..1（C box1+dispatch2）：设备 out[0:4096]==a3521e7e… 逐字节 h1_exact（`notes/xmnpu-p2-ab2b-p0d-b8-device-result.md:17`）；B box8/dispatch2/K2 最大读 row=2、读末 0x9800<0xC000 窗内（`tools/xmnpu_p2_tma_probe_p0d_b8.py:112-115,196-227`）。
- C box1→box2 为 plan 级 TMA 描述符改动（P1[1]/P3[1]，`tools/xmnpu_p2_tma_probe_p0b.py:107`），不改内核行计算（ELF body 不变 `w4b_lite.py:178-207`）；dispatch=2 下 block0/1 各算 H1row0/row1，rows0..1 应仍可达（store 是否送达 rows0..1 依赖 G3 写映射，合同 fail-closed）。

## (b) `buf c 16384 out` 确在执行前将 C 初始为 0x55：成立（静态证据充分）
- runner `tools/npu/src/xmnpu_kgraph_run.cpp:412-418` parse_init("out"/"sentinel"→2)；`:495-543` alloc_buffer init==2→`:522-523` memset(b.cpu,0x55,size)，由 `:518/:526` mem_cache_start/end 包裹（刷新到设备）；plan buf 行解析 `:1530-1543`。
- 无重上传/重置：C 无 in-file（输入仅写 ab），单发 plan 路径执行前无 reset（`reset_buf:558-570` 仅 reuse/selftest 用）；`:825` iters 默认 1、`:1205-1233` 单次 launch；`--out-file` 整块回读 `:1705-1711`，buf-summary 打印 changed_vs_0x55 `:1663-1670`。
- 可见性类比：P0-B（init=0）回读 rows2..7 全零证明 init 写设备可见（`notes/xmnpu-p2-ab2b-p0b-result-analysis.md:35`）；init=2 同代码路径仅 memset 字节不同（0x55 vs 0），无需额外设备验证。最小验证（只读）：离线 `--emit`+主机解析 buf 行即可，不需设备。

## (c) sentinel 判别性：box2_spill 可证多写；no_extra_write 与 C box1 不可区分
- box2_spill（rows2..7 任一字节 !=0x55）证写超 rows0..1；相对 P0-D-safe（C box1 已证 rows2..7 未写），唯一 plan 变量为 C box1→box2（缓冲 zero→out 不影响写，C 只写），故多写可归因 C box2（单变量纪律成立）。但证的是「多写」非「C box2 正确」——spill 字节多为未初始化 tile 垃圾/NaN（P0-B row1 全非零含 2 NaN，`p0b-result-analysis.md:30-33`），且 C_SETUP/f10 支持 box2 未证。
- no_extra_write（rows2..7 全 0x55）与「C box2 被硬件忽略 / C box1 同样输出」字节级不可区分→不能证 C box2 生效（lead 分类已自承「效果未被观察」）。
- C box2+dispatch2 可能写 rows0..2/3（G3 映射未证）：若写则 rows2/3 sentinel 被覆盖（正是 box2_spill 所测）；分类应记录实际行/字节、不预设 row2。rows0..1 比对 H1 非 sentinel；store 未写 row1 则 row1 留 0x55→mismatch（fail-closed 正确）。

## (d) 几何/窗口：物理安全、声明窗被超、风险中；B8 B 越界已消除
- C 分配 [0x4000,0x8000)（`w4b_lite.py:109-110,122`）、B 基址 0x8000/窗 [0x8000,0xC000)（`p0d_b8.py:96`）。C box2(0x1000)+dispatch2 最坏写至 0x5800(rows0..2)/0x6000(rows0..3)，均 <0x8000：无分配 OOB、不与 B 重叠（`Q106 笔记:20`）。
- 声明窗 [0x4000,0x4800) size 0x800 被 box2/dispatch2 超出；窗口 size 上限未证（G2，size 由 box 推导非窗口字，`notes/xmnpu-p2-tma-f00-f10-window-evidence-matrix.md:24`）；P0-B 仅证写至 0x5000 rc=0 无 fault，0x5800/0x6000 未测。guard 应断言写末 ≤0x8000（C 分配末）并对 fault/timeout fail-closed，记录声明窗超出为已知风险。
- B8 B 越界已消除：P0-B2' 复用 W4b-lite K=2 ELF（非 B8 K=8），最大消费 B row=2、读末 0x9800<0xC000；原「B8 K=8+dispatch2 读 B rows1..8 越 box8」不适用。

## (e) 合同/ok 最小建议
- 分类命名保留 no_extra_write/box2_spill/mismatch；优先级：先 fail-closed（rc≠0/timeout/长度≠16384/健康异常/rows0..1 含 NaN/Inf → fail、ok=false、FROZEN 不重试），再 rows0..1==H1？否→mismatch(ok=false)；是→rows2..7 全 0x55？是→no_extra_write(ok=true，探针级)；否→box2_spill(ok=false，记录行/字节/NaN/Inf)。
- ok 应表达「探针合同满足且安全」（仅 no_extra_write 为 true），非「C box2 正确」；建议结果加 `cbox2_proven:false` 字段，结论显式写明：no_extra_write 不能证 C box2 生效、box2_spill 证多写但不证正确，二者均非生产 PASS。
- NaN/Inf 在 rows2..7 → 记录为异常字节、归 box2_spill 并标垃圾特征；NaN 在 rows0..1 → fail-closed（H1 expected 无 NaN，P0-D nan=0）。
- beam 实现注意：新 plan SHA/marker/合同/8 个 non-waivable 码（waiver 数随 ELF 策略）、plan buf 行 `buf c 16384 out`、guard strict+`--no-waiver` 负例、`--local-only`/静态/负例全过再触设备；单窗需 lead 批准+ds 子代理，持锁/timeout 30/boot_id/runner SHA/健康/清理/FROZEN。

## 最小修正/阻塞
- 无硬阻塞。修正：(1) 合同不预设 spill 行（记录行，G3 未证）；(2) 结果加 cbox2_proven 字段并结论写明 no_extra_write 不能证 C box2；(3) guard 断言写末 ≤0x8000 并对声明窗超出/fault/timeout fail-closed；(4) ok 仅 no_extra_write 为 true，spill/mismatch 均 ok=false。

## 不能声称项
未触设备/未跑 adb/NPU/未改代码/未 push，仅新增本笔记；dispatch×C box 写行映射（G3）、窗口 size 上限（G2）、C_SETUP/f10 box2 语义、C box>1 正确性、row1 权威 oracle 均未证/不可声称；不预测设备结果当事实；不声明显式授权/设备批准。