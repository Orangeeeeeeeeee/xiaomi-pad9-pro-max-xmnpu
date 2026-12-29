# Q133 — AB2b 完成度复核与下一步最小安全方案（主机只读/离线）

> 2026-12-29；本地 Qwen 子代理；工作树 qwen_ab2b_completion_gap @fa9ee27（main R147）。未触设备/adb/NPU、未改代码/工具/guard/plan/阈值/现有文档/SDK、未 push；仅新增本笔记。依据：ledger、dispatch4/m8n 证据、Q125/Q129/Q130/Q132、路线图 §0、M8N 合同/生产笔记；三套 AB2b 测试实跑复核。

## 1. AB2b"完整实现"验收/完成定义（事实=已核；推断=设计；待证=需设备/后续）
- 核心计算语义：A[8,8]×B[8,512]→C[8,512] f32，两步 rn f32（prod=rn(A·B)、acc=rn(acc+prod)、k 升序、无 FMA/重排/f64）。事实：M8N 固定几何 8 行 16384B bit-exact（设备 20261229_004200 out sha 6a421aa8==expected；主机 49/49+16/16）。**达成**（固定几何）。
- 通用部署路径：CLI/API 真实 A/B + input.bin 落盘交付 + 设备 runner。事实：API 支持真实 A/B（compile_model m8n_*、真实 run_reference、fail-closed E_M8N_INPUT_REQUIRED）；**未达成**：CLI 无真实 A/B 参（API-only）、compile_model 不写 input.bin、设备侧 32768B ab 交付未闭环。
- 固定 M8N 生产：M=8,K=8,N=512。事实：冻结 plan 4293a675/ELF fa430f55/expected 6a421aa8/input b762a11c；设备单窗 PASS；主机闭合。**达成**（固定几何探针，非通用 GEMM；C box2 未证、f10 未解、v1.0 暂停）。
- 异常诊断：fail-closed/分类码。事实：E_M8N_INPUT_REQUIRED/E_DTYPE 有效；**未达成**：非有限值（NaN/Inf）未检查（pack/validate 静默打包）、m8n_inputs/m8n_allow_synthetic 未测。
- 结论：完整实现=四维全达成；当前核心语义+固定 M8N 生产达成，通用部署路径+异常诊断未达成。**不把 M8N 固定几何或探针1 PASS 等同通用 AB2b 全解**。

## 2. 几何/合同/安全：8 节点/8 行 AB2b 路线
- M8N 路线（已证）：8 节点×dispatch=1×K=8 共享 B box8，全 8 行 16384B bit-exact（ab2b_m8n_evidence_20261229_004200 已核实：result ok/match、out sha 6a421aa8==expected、undefined_rows=[]）。条件：固定几何、B 常量 initializer、A 运行时输入。风险无、成本低（已完成）。**推荐：8 行 AB2b 的已验证路线**。
- dispatch4 路线（机制探针）：C box1+dispatch=4、K=2，rows0..3=H1 外推（rows0..1 a3521e7e…、rows2..3 4470f7ce…）、rows4..7 sentinel。仅证 dispatch=4/K=2 下 4 行（G3 机制），**不证 8 行、不证 C box2**；声明窗超 0x1800 KNOWN RISK、G2 未证。成本中。**推荐：非 8 行目标所需；仅 G3 机制证据**。
- C box2/两次 dispatch/新 ELF：P0-B2' C box2 FAIL（box2_spill：row2 spill 垃圾，cbox2_proven=false）；f10 未解、无权威 C box>1 模板、窗口 size 未知。**8 行 AB2b 无需此路线**（M8N 已给 8 行）。**推荐：不需要；探针2 暂缓**。
- 结论：8 节点/8 行 AB2b 已由 M8N 既有证据覆盖；dispatch4 rows0..3 是机制探针（G3），非 8 行证明；C box2/新 ELF 非 8 行目标所需。

## 3. 下一步最小安全行动（host-only 优先）
- a) M8N CLI/设备输入闭环（主机）：①CLI 加 --m8n-a/--m8n-b（或 --input-hex）传 compile_model；②compile_model 写 input.bin（32768B ab）到 out_dir 供设备交付；③补 m8n_inputs/m8n_allow_synthetic 测试；④pack/validate 加非有限值（NaN/Inf）拒绝+诊断；⑤清测试死代码。验收：CLI 传真实 A/B、input.bin 落盘 32768B、非有限值拒绝、测试覆盖、冻结 SHA 不变、49/49+ 过。
- b) 探针2（C box2/f10）：前置不具备（无权威 C box>1 模板、f10 未解、窗口 size 未知、P0-B2' 失败）。**不需要现在做**；若后续需要，前置=新 ELF+权威 oracle+安全审查。
- c) 探针3（row2 确定性）：M8N 已给 8 行 bit-exact，价值低（只读复用 p0b2、不证 C box2）。**不值得做**。
- d) 其他主机工作：M8N CLI 闭环（a）为主；非有限值策略、m8n_inputs/allow_synthetic 测试、input.bin 落盘均主机侧、推进完整度。
- 可派发任务：①M8N CLI 真实 A/B 参+input.bin 落盘（主机，验收见 a）；②M8N 非有限值检查+m8n_inputs/allow_synthetic 测试（主机，验收见 a）；③（可选）dispatch4 工具清理（D4_CLASSIFICATIONS 词表、guard 7 码 dead、陈旧 dispatch=2 文案、production_ready 字段——属 dispatch4 工具，非 M8N）。
- 不做什么/不重试：不触设备/adb/NPU；不重试探针2（C box2，P0-B2' 失败 box2_spill，同窗不重试）；不做探针3（价值低）；不 push、不改代码/工具/guard/plan/阈值/现有文档/SDK（仅新增笔记）；不宣称设备生产闭环（主机侧）。

## 4. R147 文档/SDK/ledger 一致性复核（只读）
- 一致：M8N 证据 8 文件/result ok/match/out sha 6a421aa8/undefined_rows=[]/ts 20261229_004200 与 ledger §10.8/toolchain-status §R147 一致；SDK 镜像 8 文件 diff 全 SAME；CHANGELOG R147 一致；main HEAD=fa9ee27。
- 缺漏：①notes/xmnpu-p2-ab2b-dispatch4-device-result.md:23 列 9 个证据文件，目录实有 10（漏 artifact_SHA256SUMS.txt）；②同笔记未注明 RUNNER_RC/attempts/FROZEN 在 device_run.txt/commands.txt（非 result.json）；③M8N 缺口列表（ledger:409/toolchain-status:3528/production-impl:31）引"Q130 4 项建议"属归属错误——Q130=dispatch4 探针复核（159420e 仅含 dispatch4-impl-review.md），其 4 项建议针对 dispatch4 工具；M8N 建议在 Q132（m8n-input-review.md:23-24）。
- 三套 AB2b 测试实跑：dispatch4 12/12、M8N 生产 49/49、M8N 探针 16/16 全 OK（主仓 mlvenv，TMPDIR=/vol1）；QA 30/30 未重跑（worktree 无 artifacts fixtures，R147 集成批已验）。

Blocker：无硬阻塞。文档缺漏③为归属错误（低严重度，不影响设备结果）。