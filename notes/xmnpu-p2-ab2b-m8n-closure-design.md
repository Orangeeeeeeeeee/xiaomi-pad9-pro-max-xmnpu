# Q134 — M8N 生产闭环接口/验收合同设计（主机只读）

> 2026-12-29；本地 Qwen 子代理；worktree qwen_m8n_closure_design @fa9ee27。只读源码/笔记，仅新增本笔记并 commit；未触设备/adb/NPU、未改代码/工具/guard/plan/阈值/现有文档/SDK、未 push。依据：Q132（m8n-input-review）、Q133（completion-gap）、impl 笔记、xmnpu_compile.py / xmnpu_p2_tma_probe_m8n.py / test_xmnpu_m8n_production.py 实读。
>
> **集成裁决（Q135 `c783456` / lead，R149）**：CLI 错误统一退 `EXIT_ERROR=2`，不采用本文“退1”；非有限值在 compile 汇聚层映射 `E_M8N_INPUT_NONFINITE`（不被 E_INTERNAL 吞）；互斥/conv 守卫及 `m8n_inputs` mapping B 一致性在 API/编译层同拒；实现见 `375edfb`。

## 1. CLI 合同（沿用 lead 参数名，与 API 参一致）
- 新增 4 参：`--m8n-ab FILE`（32768B packed）、`--m8n-a FILE`（256B=64 f32 LE，8x8）、`--m8n-b FILE`（16384B=4096 f32 LE，8x512）、`--m8n-allow-synthetic`。输出目录沿用现有 `--out`（**非 `--out-dir`**）；input.bin 落 `--out DIR`。
- 互斥/组合：`--m8n-ab` 与 `--m8n-a`/`--m8n-b` 互斥（同给→E_M8N_INPUT_REQUIRED 退 1）；`--m8n-b` 单独→错（需 A）；`--m8n-a` 单独合法（B 取 initializer）；任一 `--m8n-*` 配 `--gemm-backend conv`→E_GEMM_M8N_BACKEND_REQUIRED；`--analyze-only` 下 `--m8n-*` 忽略（输入解析在 analyze_only 早退之后，compile:872 vs 903），但 CLI 仍先验文件存在/尺寸。
- B 关系：`--m8n-b` 与 initializer B 须**逐位一致**，否则新码 `E_M8N_B_MISMATCH`（含双方 sha256）；一致→`b_source=cli`。理由：冻结配方 B 与模型绑定，静默覆盖违反 fail-closed 口径；"覆盖+元数据"方案被否。
- 文件/尺寸错：缺文件、A≠256 / B≠16384 / ab≠32768 → E_M8N_INPUT_REQUIRED 含期望/实际字节。真实 A/B 下 `--reference` 可用（不再 E_M8N_INPUT_REQUIRED）。**不加 `--input-hex` CLI**（32768B→65536 字符参数笨重；API input_hex 保留）。help 更新 `--gemm-backend` 与新参说明。

## 2. input.bin 合同
- 时机/条件：`_m8n_converted` 且**真实非合成**输入且 out_dir 且 emit_plan（与冻结 ELF 同块，compile:1138/1145）；合成（含 allow_synthetic）**不写**——无文件=无真实输入，防设备误跑零输入。
- 路径/内容：`out_dir/input.bin` 固定名；内容=32768B packed ab（==`result.m8n_ab`==hex IR init 字节）。原子写：同目录临时文件+`os.replace`；覆盖旧文件（与 plan.xkg/ELF 覆盖一致），sha256 入 report 可追溯。除既有 plan.xkg/ELF/ir_v2.json/compile_report.json 外仅新增此文件。
- 元数据/一致性：`m8n_input` 扩展 `path`/`source`/`b_source`（不新增 dataclass 字段；sha256/synthetic 已有）；`report["artifacts"]["m8n_input"]={name,path,bytes,sha256,synthetic:false}`。`run_reference` 用同一字节真算→参考输出对应 input.bin。冻结 plan 4293a675 / ELF fa430f55 / expected 6a421aa8 **不变**（input.bin 为附加产物，plan 模板 `buf ab ... zero` 与输入无关）。API/CLI 同 out_dir 同字节。

## 3. 非有限值合同
- 双层拒绝：probe 层 `pack_m8n_ab`（A/B 各自）与 `validate_m8n_ab`（packed A 区+B）加 `isfinite`→ValueError（护直接调用者）；compile 层 `_resolve_m8n_ab_input` 汇聚点（5 路径都收敛于 packed，compile:658）查非有限→`XmnpuError` 新码 `E_M8N_INPUT_NONFINITE`（含张量名/来源/个数；probe 的 ValueError 否则经 main 泛型捕获变 E_INTERNAL）。
- 覆盖 A/B/ab/list 输入（list 经 `_m8n_as_f32` 静默转 f32，NaN/Inf 仍被 pack 检查捕获）与 initializer B（来源标 `graph_initializer`）。`allow_synthetic` 下**仍拒绝**非有限（合成仅替代"无输入"为零填充，零有限；不得洗白坏输入）。参考计算前拒绝（NaN 经两步 rn f32 静默传播、设备内核不陷阱，主机拒绝是唯一门）。不静默忽略：退 1+结构化诊断。

## 4. 测试清单（必须 vs 建议）
- **必须**：①CLI `--m8n-a`+initializer→ok/synthetic=False/sha 合 pack/input.bin 32768B；②CLI `--m8n-ab`→ok/input.bin；③CLI a+b 文件（一致）→ok；④互斥→退 1；⑤`--m8n-b` 单独→错；⑥缺文件/错尺寸→诊断；⑦非有限 A/B/ab/list/allow_synthetic 下→E_M8N_INPUT_NONFINITE；⑧CLI `--reference` 真 A/B→outputs_fnv64==simulate(pack) 逐位；⑨`--reference` 无输入无 allow→E_M8N_INPUT_REQUIRED（CLI 变体）；⑩`--m8n-allow-synthetic --reference`→ok/synthetic=True/无 input.bin；⑪API `m8n_inputs` {a,b}/{ab} 映射（Q132 缺口3）；⑫input.bin 内容/sha/report artifacts、CLI==API；⑬冻结 SHA 不变（含写 input.bin 时）；⑭默认 conv 不变（无 input.bin/m8n_input None）；⑮`--m8n-*` 配 conv→E_GEMM_M8N_BACKEND_REQUIRED；⑯B 不一致→E_M8N_B_MISMATCH；⑰现有 49+16 不退化；⑱guard waived=18/--no-waiver FAIL 18 不动。
- **建议**：清死代码（test_f64_tolerance_note cf/cf2、test_sample_inputs_path `if False else`、test_pack_error_failclosed_compile 过宽 assertRaises，Q132 缺口6）；`_extract_m8n_b` dtype 校验；input.bin 覆盖/原子写测试；`--json` 含 artifacts；analyze_only 忽略行为测试。
- QA 30/30：本 worktree 无 artifacts/ fixtures（Q133 已证），由集成批跑；guard/阈值/plan 不动。

## 5. 最小实现点/风险/对齐（给 beam）
- compile.py：argparse ~1382 后加 4 参；main() ~1424-1455 读文件/尺寸/互斥/conv 守卫并转 f32 ndarray 传入 compile_model（1456-1483 现未传任何 m8n 参）；`_resolve_m8n_ab_input`(593-659) 加 B 一致性+非有限汇聚点；M8N 块(897-942) emit_plan 内原子写 input.bin+元数据。probe：`pack`(1194-1218)/`validate`(1227-1242) 加 isfinite。测试加新类（入口 unittest.main:766）。
- 风险/边角：API `m8n_a/b` 收 list/ndarray f32 **不收原始 bytes**（`_m8n_as_f32`:1182 np.asarray(bytes)→uint8→ValueError），CLI 须转换；`sample_inputs` 仅 API（CLI 不暴露）；out_dir 不存在→makedirs exist_ok(832)，写失败包 OSError（仿 1160-1164）；文件须小端 f32（主机 x86 LE，文档注明）；bundle_dir 不含 input.bin（后续）；**Q130 4 项属 dispatch4 工具**（Q133 §4 归属错误，ledger:409/toolchain-status:3528/production-impl:31 由集成批文档修正），不混入本次。
- beam 对齐：`.worktrees/beam_m8n_closure` 现 @fa9ee27 干净无提交；本合同为对齐基线，参数名/语义若需偏离先报 lead 裁决。
- Blocker：无硬阻塞。新码 2 个（E_M8N_INPUT_NONFINITE / E_M8N_B_MISMATCH）与"B 不一致=错误（非覆盖）"为设计决定，需 lead/beam 确认。
