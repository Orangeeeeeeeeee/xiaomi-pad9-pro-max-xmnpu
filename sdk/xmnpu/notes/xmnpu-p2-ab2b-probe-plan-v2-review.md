# P2-AB2b 探针方案 v2 复核（Q129，主机只读）
> 2026-12-29；本地 Qwen 子代理；基线 0ff79cf；复核 beam `notes/xmnpu-p2-ab2b-probe-plan-v2.md`（49 行）。范围：仅主机只读/离线，未触设备/adb/NPU、未改代码/工具/guard/plan/阈值/现有文档/SDK、未 push、未用临时文件；仅新增本笔记。[事实]/[推断]/[待证]。

**总判定**：方案总体可执行、几何安全论断成立、安全门合规；**探针4 第39行表述过强须修正**，探针1 有 3 处精度须收紧。支持探针1 作首选机制探针（若需 G3/G2 证据），但 M8N 软件集成优先。

**探针1（C box1+dispatch4，plan-only）——可执行/低风险**
- 几何[事实]：复用 W4b ELF `9bda4e7d`/input `ed132985`(32768B，A/B 各 8×512)属实(w4b_lite.py:78-79,124)。"B box8"=**P0-D 计划几何**(B box2→8 仅改 plan、无需新 ELF 字，p0d_b8.py:1-16,101)，非 W4b-lite 原始 box2——正确但宜注明源自 P0-D。
- 边界[事实]：dispatch=4→A 行0..3(=dispatch-1)✓；B 最大消费行 (4-1)+(2-1)=4、读末 0x8000+5×0x800=0xA800<0xC000(B 窗[0x8000,0xC000)，p0d_b8.py:112-115)✓；C 写行0..3、写末 0x6000<C 分配末 0x8000/不碰 B✓；声明窗[0x4000,0x4800)超 0x1800✓(cwindow-risk-audit:23)。注：dispatch=4 数值系由 dispatch=2 公式**外推**[推断]，标[事实]略强。
- oracle[事实+推断]：H1 `C[d,i]=rn(rn(1+A[d,0]·B[d,i])+A[d,1]·B[d+1,i])` 已参数化 d(`_predict_row(name,d)` w4b_lite.py:772，d=3→B[4])，输入含 A0..3/B0..4，**可外推 rows0..3/expected 8192B**(现 4096B/COMPARE_ROWS=(0,1)/UNDEFINED=2..7，:126-130)，无需新输入；但须改 oracle 循环/expected/compare 范围，**非 plan-only**。
  - **必须修正**：rows2..3 期望以"H1 外推到 d=2,3"为前提，此即 **G3 假设本身(未证)**，探针实为假设检验(匹配→G3 证，不符→G3 未证)；第19行"能证 d=4 产 4 正确行"宜改"能证 rows0..3 与 H1 外推一致(rows2..3 为 G3 假设检验)"。分类缺"rows0..1 符但 rows2..3 已写且≠H1(G3 否证)"显式分支(现归 fail-closed，安全但欠判别)。
- guard/waiver[事实]：硬编码 d=2 三处属实(w4b_lite.py:95、guard.py:8575、guard.py:14321)；Q110 另列 w4b_lite.py:431-434,467,1257,1269、guard.py:8565,14268 等，宜补全。新合同 dispatch=[4,1,1]/non-waivable、waiver=12 不变(同 ELF)与 Q110§4 一致；不改既有合同正确。安全门(单窗/flock/timeout30/boot_id/runner SHA/健康/清理/FROZEN 不重试)合规。
- 能证/不能证[事实+推断]：能证 d=4 产 4 行与窗超限是否 fault；不能证 C box2/M8N/8 行/f10——准确。定位：非 M8N 替代(K=2/4 行 vs M8N K=8/8 节点)，作 P0-B2' 失败后备机制探针合理(G3 为"AB2b 全解"必须项)，生产价值有限。**是否第一探针**：若需 G3/G2 机制证据，探针1 是剩余选项中风险最低/最可行者(优于 Phase1/等待 C box2)；若仅推进 M8N，不必先做。

**探针2（新 ELF C box2/f10）——前置充分，候选均不可直接执行**
- 前置[事实]：静态 decode/仿真、权威模板/row2 oracle、窗口 size 上限、独立安全评审、guard 新合同、user/lead 批准——充分、无明显遗漏(与 f00-f10-decode V2 deferred/Q98 一致)。
- 候选[事实]：(a) f10 bits3:1 最小编辑——f10 语义未解(bits3:1=3/6/7 仅强推断，.text 无消费者)；(b) 2-desc 搬 C_SETUP——前置词 21/21 不同不可搬(plan:8)；(c) Q98 全仓扫描**零权威 3-desc C box>1 样例**(厂商库 3-desc DemoAdd C f10 恒 0x1006)。三者均不可直接上设备，判断成立。
- 遗漏[事实]：现有证据下**无可安全设计的新 ELF 探针**；所需最小静态证据=f10 消费点/位域、权威 box>1 样本、窗口 size 上限、C_SETUP 词17×box 行数关系。Q98 已证权威 box>1 样本不存在→该证据路径受阻。
- 主机静态 decode 可行路径[推断]：Q89 已函数级解码 TMA 构造链(`populateTmaDescription` 0x60ec7c→`xnnlInitTmaLsDesc` 0x571e60→`MIBoxTmaLsArgsInit` 0x85fbc，llvm-objdump)；MIBoxTmaLsArgs 布局[L2 直证]，但 E/F/I/J/K/L 六数组映射未解[推断]。沿此链深挖 f10 位域/C_SETUP 语义可行但非平凡；动态仿真不建模硬件 TMA、难解 f10；runner 无 TMA dump 接口(f00-f10-decode)，设备只读 dump 风险高、当前不建议。

**探针3（Phase1 row2 确定性）——评估准确，排后**
- 分类/价值/成本[事实]：只读、复用 p0b2 无新 ELF、需单窗/flock/timeout30/SHA；**不能证 C box2**(Q120/plan:10)；row2 现观测为未初始化垃圾(NaN 非 canonical 0x7fc00000、无结构浮点，p0b2-result-analysis)。确定性/输入无关判别有价值但 M8N 价值低。建议 M8N 目标下排后、仅专门关心 row2 性质时做——同意。

**探针4（窗口语义）——第39行须修正**
- **纠正**[事实]：plan:39"P0-B2' 已证明窗声明不拦写[事实]"**过强且归因不当**。最干净证据是 **P0-B**(dispatch=1、C box2、row1 写至[0x4800,0x5000)超声明窗 0x800、RUNNER_RC=0 无 fault，cwindow-risk-audit:9-13)；P0-B2' 仅佐证 row1 越窗被写(且 row2 垃圾)。**仅 n=1/dispatch=1/0x800 超窗**，G2 硬件 size 上限未证，**不能外推 0x1800**(cwindow-risk-audit:44-46)；且与 plan:14/19"声明窗超 0x1800 为 KNOWN RISK/G2 未证"**自相矛盾**。宜改："P0-B(dispatch=1)证 0x800 超窗一行未 fault、硬件未按声明窗截断；n=1、G2 未证，不能外推 0x1800"。
- "size 由 box 推导"为[推断](窗口字无 size 字段、lo32=base、size 由 box P3[1] 派生、runner build_tma_desc 无 size 校验，cwindow-risk-audit:11-12)——plan:9 已标[推断]，准确。
- 解窗口语义所需额外证据[待证]：硬件窗口 size 上限(G2)、窗口字 hi32 角色 tag 语义、size-by-box 确证、更大超窗(0x1800)反证实验。

**综合建议**
1. **优先 M8N 软件集成**(R145/Q128 后，IR op+lowering+CLI，不依赖 C box2)——与 Q105/Q110 一致，同意。
2. **探针1 可执行**：若需 G3/G2 机制证据，排单窗(需 lead 批+ds 子代理；新探针变体+新 guard 合同 dispatch=[4,1,1]/non-waivable+oracle 扩 rows0..3/expected 8192B+guard 静态断言最坏 C 写末 0x6000≤0x8000)；不排 dispatch8/多轮(B 行8 越界)；复用 ELF 9bda4e7d、无新 ELF/waiver。
3. **探针2 暂缓**：前置未满足(f10 语义/权威样本/窗口 size 未解)，不上设备；沿 Q89 链做主机静态 decode。
4. **探针3/4 可选**，不阻塞 M8N/生产。
- 需批准：探针1/2/3 设备窗、新 guard 合同/waiver、P0-B2' 后续任何新 ELF。
- blocker[事实+待证]：无权威 C box>1 模板(Q98 零命中)、f10 语义未解、窗口 size 上限未知(G2)、工具硬编码 d=2、G3 未闭合。