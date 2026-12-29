# Q136 — AB2b 完成度审计（R149 后，主机只读）

> 2026-12-29；本地 Qwen 子代理；工作树 qwen_ab2b_completion_audit @64ef11f（main R149）。未触设备/adb/NPU、未改代码/工具/guard/plan/阈值/现有文档/SDK、未 push；仅新增本笔记。依据：Q133 四维、R147–R149 commits、Q134/Q135、ledger §10.8、toolchain-status §R149、production-impl、设备证据 20261229_004200；两套 AB2b 测试实跑复核。

## 1. 逐维核验（事实=已核；推断=设计；不宣称=未证）
- ① 核心语义 **达成**：M8N 固定几何 A[8,8]×B[8,512]→C[8,512] f32、两步 rn 无 FMA；`_apply_ab2b_m8n_conversion`（tools/xmnpu_compile.py:59-153）强制精确几何/无转置/alpha=1/无 bias，dtype 不符→E_DTYPE、几何不符→E_GEMM_M8N_GEOMETRY。设备 20261229_004200：8 节点×dispatch=1×K=8、B box8、out sha 6a421aa8==expected、undefined_rows=[]，与代码一致。边界：仅固定几何，非 Route A/通用 GEMM/其他形状。
- ② 固定 M8N 生产 **达成**：ONNX→gemm_f32_m8k8_ab2b→lowering→冻结产物；plan 4293a675/ELF fa430f55/expected 6a421aa8/input b762a11c 不变（TestM8nShasUnchanged 断言）。CLI/API 真实 A/B、input.bin 原子写（真实非合成才写）。探针 input `make_probe_ab2b_input`==设备 input b762a11c（实算核实）。57/57 测试 PASS（实跑；Q133 时 49，R149 扩至 57）。**设备证据迁移**：CLI 产出与设备已验产物 SHA 全同→固定 M8N 可免新窗；设备侧 production runner 经 CLI out_dir 未实跑，仅操作性文件名适配缺口（CLI 写 plan.xkg/input.bin，探针脚本用 tma_ab2b_m8n_m8k8n512.*），非语义缺口。
- ③ 通用部署路径 **达成（限 M8N 固定几何）**：CLI --m8n-ab/a/b/allow-synthetic/--out、input.bin、--reference、--analyze-only；SDK 镜像 xmnpu_compile.py 与 worktree 全同。bundle_dir 不含 input.bin——不阻断（设备 runner 消费 out_dir 含 input.bin，非 bundle_dir）；但 bundle_dir 非完整独立交付。"通用部署"指 M8N 固定几何，非任意 GEMM；设备 runner 可直接消费 out_dir。
- ④ 异常诊断 **达成**：NaN/Inf 双层拒绝（probe pack/validate + compile 映射 E_M8N_INPUT_NONFINITE，allow_synthetic 仍拒）、B 不一致 E_M8N_B_MISMATCH、几何 E_GEMM_M8N_GEOMETRY、dtype E_DTYPE、backend 守卫 E_GEMM_M8N_BACKEND_REQUIRED、默认 conv 守卫、互斥/尺寸/缺文件（CLI）、统一退码 2；fail-closed、无静默降级。**低严重度缺口**：API 层互斥未拒（ab 静默优先），仅 CLI 拒；toolchain-status R149"互斥/API 同拒"对 API 互斥略过强（非阻断：确定性优先、B 仍校验、输入仍真实、CLI 为生产入口）。
- ⑤ 证据/文档：toolchain-status §R149/ledger §10.8/impl/Q134/Q135 基本一致；SDK 镜像全同；测试计数 57/57+16/16 实跑核实无夸大（QA 30/30 未在 worktree 重跑，R149 称集成批已验）；根 README 无 R149 专条（高层快照，轮次记录在 toolchain-status/ledger）。唯一过强声明见④。Q133 缺口②④已由 R149 关闭，四维全闭合。

## 2. 结论
- **AB2b 可宣称"完成"**（按 Q133 四维 + 固定 M8N 口径）。明确限制/不宣称：仅固定几何 M=8,K=8,N=512 f32，非任意/通用 GEMM；C box2/f10/窗口上限/通用 GEMM 未证（非固定 M8N 所需，保留为未证非阻断项）；设备侧 production runner 经 CLI out_dir 未实跑（证据经 SHA 匹配迁移，探针设备跑=生产产物设备跑）；API 互斥未拒（低严重度）；v1.0 暂停。
- **v1.0 恢复（用户 m04387"AB2 完整实现后再 v1.0"）：条件性恢复**。AB2b（固定 M8N）四维完成=关键前置；但广义"AB2 完整实现"（C box2/f10/通用 GEMM）未完成且非固定 M8N 所需。前置：(a) 用户接受固定 M8N 口径；(b) C box2/通用 GEMM 明确延后为非阻断；(c) 收尾 v1.0 待办（见 §3）。决定权在用户。

## 3. 下一步建议（最小）
- v1.0 恢复待办：Q101 文档审计、D1–D9 决策（用户）、v1-perf、发布收尾、M2 未达/验收 3/4 PARTIAL 口径。
- AB2b 任务树收口：探针1（dispatch4）已 done 可关闭；探针2（C box2）前置不具备→暂停/保留未证非阻断；探针3 价值低→关闭；C box2/f10/窗口上限/通用 GEMM 保留为未证非阻断项。
- 可选（非阻断）：修正④ API 互斥过强声明或补 API 层互斥拒绝；设备侧若需 CLI out_dir 实跑，做 runner 文件名适配（单窗、持锁、需用户/lead 批准）。
- 不做什么：不触设备/adb/NPU、不重试探针2、不 push、不改代码/工具/guard/plan/阈值/现有文档/SDK（仅本笔记）。
