# P2-AB2b 替代路径：M8N 能否绕过 C box2（Q122，主机只读/离线）
> 2026-12-29；基线 18293d6；仅新增本笔记，不触设备/不改代码/不 push。事实=设备/代码直证；推断=外推；待证=需新证据。
## 结论
- M8N 不需 C box2 且已绕过：8 节点×dispatch=1×K=8×C box1×共享 B box8，设备单窗 PASS 16384/16384 bit-exact（m8n.md:4,128）。C box2 仅"单节点多行 C"才需；M8N 每节点 dispatch=1 只写 1 行。【事实】
- C box1+更大 dispatch 不能替代 M8N：ELF 9bda4e7d 为 K=2 且 body 按 B[d+k] 取数（dispatch 偏移语义），与 M8N（K=8、各节点读全 8 行 B）数学不同；dispatch=4 仅产 4 行、dispatch=8 致 B 行8 越界。【事实+推断】
- 多轮 dispatch=2 亦非 M8N：末组（行6..7）需 B 行8 越界；K=2 语义≠M8N、4 次 launch 成本高于 M8N 单窗 8 节点。【推断】
## 成功判据与几何（M8N）
- 判据：M=8,K=8,N=512 f32→C 8 行×512=16384 B 全 bit-exact；需 A 8 行（节点 d 读 A 行 d 全 8 列）、B 8 行（共享，每节点读全 8）、C 8 行（节点 d 写 C 行 d）。
- 映射：节点 d→A subbuf ab+d*2048（行 d）/C subbuf c+d*2048（行 d）、共享 B ab+16384（8 行）；dispatch=1/block=512/K=8 静态展开；A/C box1、B box8 窗 [0x8000,0xC000)（m8n.py:84-123,148-156）。【事实】
## 替代路径几何/安全（ELF 9bda4e7d，K=2，C box1，B box8 窗 [0x8000,0xC000)；B 最大消费行=(d-1)+(K-1)，p0d_b8.py:112）
| 方案 | C 行 | B 读末 | C 写末 | 安全 | 是 M8N |
|---|---|---|---|---|---|
| dispatch=2（P0-D 已证） | 0..1 | 0x9800 | 0x5000 | 安全 | 否(K=2) |
| dispatch=4 | 0..3 | 0xA800<0xC000 | 0x6000<0x8000 | 物理安全；声明窗超 0x1800(G2 待证) | 否(4 行) |
| dispatch=8 | 0..7 | 0xC800>0xC000 | — | B 行8 越界，不安全 | 否 |
| 两组 4 行 | 0..7 | 第二组需 B 行8 | — | 越界，不安全 | 否 |
- G3 待证：d=2,3 写行映射/偏移仅外推（K=2 ELF 只证至 d=1；W4a d=8 为 K=1 异 ELF 1b34824c，不能外推）。oracle rows0..3 可由 input ed132985 预测（expected 8192B），需改代码非 plan-only。【事实+推断】
## 不依赖 C box2 的其他路线
- M8N 本身：已设备验证绕过 C box2，探针专用/opt-in 候选（未接 IR/lowering/CLI，Q105/Q110/Q111）。【事实】
- W4a（d=8,K=1,C box1,ELF 1b34824c）：设备 PASS 8 行，但 K=1 退化，仅 G3 机制演示。Route A（MatMul→1×1 conv f16）：通用 GEMM 默认，非 TMA 探针。【事实】
- 新 ELF C box>1 / 2-desc 族（24 词 C_SETUP,f10 0x100c）：无权威 box>1 样本、前置词 21/21 不同不可搬；阻塞待 f10 解码/权威样本（G1/G4）。【待证/未知】
## Phase 1（设备只读测 row2 确定性）价值
- 能区分 row2 确定性源/随机未初始化/输入无关；**不能**证 C box2 正确性（无权威模板/oracle）、不能改"C box2 未证"结论。对 M8N 价值低（已绕过）。【事实+推断】
- 建议：M8N 目标下不值得占设备窗；仅专门关心 row2 性质时做（需 lead 批+ds，单窗/flock/timeout30/SHA 核对/异常即停 FROZEN）。
## 最小 plan-only 探针（C box1+dispatch=4，回应"验证 C box1"）
- 前提：C box1 已被 P0-D(d=2)/M8N(d=1)/W4a(d=8) 设备验证；本探针新增=G3(d=2,3)+G2(窗超限)，非验证 C box1 本身、非 M8N 替代（仅 4 行/K=2）。
- 规格：dispatch=4（安全上限；d=8 因 B 行8 越界不可用），复用 ELF 9bda4e7d/input ed132985，C box1，A/B 窗与 box 不变仅改 dispatch。边界：A 行0..3（窗超非硬界）、B 行0..4 读末 0xA800<0xC000、C 行0..3 写末 0x6000<0x8000（声明窗超 0x1800=KNOWN RISK）。
- oracle/分类：rows0..1 H1（已证）+rows2..3 期望（input 可预测，expected 8192B）→dispatch_rows_ok；rows2..3 sentinel/garbage→no_extra_rows；rows0..1 mismatch/NaN/Inf→fail-closed FROZEN。
- 需新 ELF/runner？否；但需新探针变体+新 guard 合同（dispatch=[4,1,1]、non-waivable）+oracle 扩展——工具硬编码 dispatch=2（w4b_lite.py:95,guard.py:8575,14321），非纯 plan edit。安全门：单窗/flock/timeout30/SHA 核对/健康/清理/FROZEN 不重试。
- 能证：d=4 产 4 正确行（G3）、窗超限是否 fault（G2）。不能证：C box2 正确性、M8N(K=8)、8 行、生产可用、f10 语义。
## 下一步/需用户裁决
- M8N 目标：无需 C box2/无需 dispatch 探针（M8N 已设备验证绕过）；生产化走 Q105 §3（IR op+lowering+CLI），属软件集成。
- 若验 G3/G2（P0-B2' 后备机制探针）：可排 dispatch=4 单窗（需 lead 批+ds，按上规格）；不建议 dispatch=8/多轮（B 越界）。C box2 正确性需新 ELF 模板/权威样本/设备 oracle（Phase1 不能证），不盲目探窗。
- 待裁决：是否排 dispatch=4 机制探针（非 M8N 必需）；是否做 Phase1（M8N 目标下价值低）。