# P2-AB2b 剩余探针方案 v2（主机离线设计）
> 2026-12-29；worktree beam_ab2b_probe_plan @f61f763；仅新增本笔记，不触设备/不改代码/不 push。标 [事实]/[推断]/[待证]。

## 已知（核验）
- M8N 已设备 PASS（20261229_004200，16384/16384 bit-exact），绕过 C box2：8 节点×dispatch1×K8×C box1×B box8；R145 待集成。[事实]
- C box1+dispatch4 仅 4 行/K=2，不能替代 M8N；dispatch8/多轮因 B 行8 越界不安全；工具硬编码 d=2（w4b_lite.py:95, guard.py:8575,14321）。[事实]
- P0-B2' C box2 单窗 box2_spill/FROZEN：rows0..1 H1 exact，row2 2042/2048 异常（6B 0x55+1 signaling NaN lane117），rows3..7 sentinel；C_SETUP/f10 仍 0x1006；仅观测额外写，C box2 未证。[事实]
- 无 C box>1 权威模板；2-desc 族 C_SETUP 24 词/f10 0x100c 前置词 21/21 不同不可搬；f10 bits3:1=3/6/7 语义 suggested，.text 无消费者。[事实]
- winC/描述符映射已证：C_SETUP 词17、winC 词105、f10 词106；host 64B TMA 描述符 C box1→box2 仅 p1[1]/p3[1] 低字节 0x0a/0x1c/0x24 1→2；窗口 size 由 box 推导[推断]、lo32=base[推断]；updateWindowCfg 不存在。[事实+推断]
- Q120 Phase1 不能证 C box2，对 M8N 价值低，需 lead 批+ds 单窗。[事实+推断]

## 探针1（优先，低风险）：C box1+dispatch4 plan-only
- 目的：证 G3（d=2,3 写行映射）与 G2（声明窗超 0x1800）；非验证 C box1 本身、非 M8N 替代。[事实+推断]
- 几何：复用 ELF 9bda4e7d…/input ed132985…、K=2/C box1/A box1/B box8、dispatch=4；B 读末 0xA800<0xC000、C 写末 0x6000<0x8000、A 行0..3；声明窗超 0x1800 为 KNOWN RISK。[事实]
- oracle：rows0..1 H1（已证）+ rows2..3 期望（由 input 计算，expected 8192B，需固定种子/参考实现/独立复算）；rows4..7 sentinel。[推断]
- 分类：dispatch_rows_ok / no_extra_rows / sentinel_mismatch / rows01_mismatch（fail-closed FROZEN）。[设计]
- 工具：新探针/guard 合同（dispatch=[4,1,1]、non-waivable）与 waiver 核算；不改既有合同；硬编码 d=2 需新变体。[事实]
- 安全门：单窗/flock/timeout30/boot_id/runner SHA/健康/清理/FROZEN，不重试。[事实]
- 能证/不能证：能证 d=4 产 4 正确行与窗超限是否 fault；不能证 C box2/M8N/8 行/f10。[事实+推断]
- 建议：若仅推进 M8N，不必先做；若需 G3/G2 机制证据，可排。[建议]

## 探针2（高风险，需先离线解阻）：新 ELF C box2/f10 模板
- 现状：无权威模板，不能直接上设备。[事实]
- 候选：(a) 改 f10 bits3:1（3/6/7）最小单字编辑；(b) 2-desc 族搬 C_SETUP（24 词、f10 0x100c）；(c) 其他模板/仿真。[设计]
- 必须先静态确定：f10 bits3:1 语义、C_SETUP 词17 与 box 行数关系、窗口 size 上限、row2 oracle、G3 写行映射、C tile/shared 内容。[待证]
- 前置：静态 decode/仿真、独立安全评审、guard 新合同/waiver、user/lead 批准；候选最小改动+fail-closed。[设计]
- 风险：OOB 写、C 声明窗超 0x1800、B [0x8000,0xC000) 重叠、row2 spill、runner 无 dump 接口。[事实+推断]
- oracle：无权威 oracle 不能判定正确性；Phase1 只能证确定性，不能证 C box2。[事实]
- stop rules：异常/超时/FROZEN 即停，不重试同窗；无权威证据前不上设备。[事实]
- 若无法设计可执行新 ELF：需额外静态证据（f10 消费点、权威 box>1 样本、仿真/decode、窗口 size 上限）。[待证]

## 探针3（可选）：Phase1 row2 确定性
- 设计：读回 P0-B2' 或新变体；同 input 重跑（row2 相同→确定性源，不同→随机）；换 input/重排（row2 不变→输入无关）。[设计]
- 分类：deterministic / input-dependent / uninitialized-ish。[设计]
- 价值/成本：只读、复用 p0b2 无新 ELF，但需单窗/flock/timeout30/SHA；不能证 C box2。[事实]
- 建议：M8N 目标下排后；仅专门关心 row2 性质时做。[建议]

## 探针4（窗口语义，不改 ELF）
- 已覆盖：C box1+dispatch4 已覆盖声明窗超限；P0-B2' 已证明窗声明不拦写（C 分配 0x8000 内、B 未触碰）。[事实]
- 若需进一步：需改 ELF window/box 或新模板；前置 Q95 静态 decode（lo32=base 推断、size 由 box 推导）、硬件窗口 size 上限未知。[推断+待证]
- 区分：已知事实与待证已列。[设计]

## 综合建议
1. R145/Q128 后：优先软件集成 M8N（IR op+lowering+CLI），不依赖 C box2。[事实+推断]
2. 若需 G3/G2 机制证据：排探针1 单窗（需 lead 批+ds），不排 dispatch8/多轮。[建议]
3. C box2/f10：等待静态 decode/仿真与权威样本，不盲目新 ELF/探窗；探针2 前置未满足前不上设备。[建议]
4. 探针3/4 仅可选，不阻塞 M8N/生产。[建议]
- 需批准：探针1/2/3 设备窗、新 guard 合同/waiver、P0-B2' 后续任何新 ELF。[事实]
- blocker：无权威 C box>1 模板、f10 语义未解、窗口 size 上限未知、工具硬编码 d=2、G3 未闭合。[事实+待证]
