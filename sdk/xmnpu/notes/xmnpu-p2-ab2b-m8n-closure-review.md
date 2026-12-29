# Q135 — M8N 闭环设计（Q134）可行性/缺口复核（主机只读）
> 集成裁决（R149）：采纳 must-fix 1–4——CLI 错误退 2（非“退1”）、非有限在 compile 层映射 `E_M8N_INPUT_NONFINITE`、守卫下沉 API/compile 层、`m8n_inputs` mapping B 一致性同查；实现见 `375edfb`。
> 2026-12-29 本地 Qwen；worktree qwen_m8n_closure_review @fa5f081；只读 main+Q134（未读/依赖 beam WIP）；仅新增本笔记+commit；未触设备/adb/NPU、未改代码/工具/guard/plan/阈值/现有文档/SDK、未 push；TMPDIR=/vol1。实证：production 49/49 PASS、probe 16；冻结 plan 4293a675 与输入 init 无关（graph_compiler.py:1231-1264 强制 gen_probe_ab2b_plan）。
## 结论
Q134 可实施、无硬阻塞；4 处 must-fix（末）。新码 2 个、B 不一致=错误、input.bin 仅真实非合成/原子写、CLI 4 参+--out 均与现有代码兼容。
## 核验（事实·行号）
- CLI：compile.py:1456-1483 现未传 m8n 参；argparse(1370-1423) 无 --m8n-*；EXIT_ERROR=2(158)，main 无退 1(1484-1504)。--m8n-* 配 conv 现静默忽略（_apply:67 conv 返 False、M8N 块 897 仅 _m8n_converted 跑）→conv 守卫/互斥皆新增。--reference 真 A/B 现 API 已可用（test:584），仅 CLI 未传参。
- 互斥：_resolve:600 先 m8n_ab、609 elif a/b，API 同给静默取 ab 无错→互斥新增。
- input.bin：现无写入；Q134 落 1138/1145 emit 块足够，analyze_only 871 早退先于 903/1137→不写（符合）。ELF 写 1150-1151 非原子，input.bin 需 temp+os.replace。m8n_input 919-931 无 path/source/b_source，path 仅 emit 块可知需回填。
- 非有限：pack(1194-1218)/validate(1227-1242) 无 isfinite（实证 NaN list/Inf B 可 pack）；_m8n_as_f32:1182 list 静默转 f32。f32 往返不漏检（"<f4" 保位型）；-0.0 有限放行（正确）。
- B 一致：_extract_m8n_b:519-543 "<f4"→f32(8,512)，与 --m8n-b 16384B 逐字节/sha256 可比；A-only/无 init/b==init 不误伤（test:584 b==init 过）。
- 测试：49/16 全过；新增不破坏现有（frozen 输入有限、TestM8nPackHelper 有限、seed1 b==init）。
## must-fix（severity）
1.【高】退码：Q134 写"退 1"，CLI 约定 EXIT_ERROR=2(158/1497)，无退 1。互斥/非有限/尺寸错应退 2（或显式定义 1 并同步 test ④），需 lead 裁决。
2.【高】非有限→E_INTERNAL：probe 加 isfinite 后 pack(619/588)/validate(558/642/589) 先抛 ValueError，汇聚点 658 永不可达→main 泛型(1498)变 E_INTERNAL。beam 须 compile 层 try/except 重抛或 pack 前显式 isfinite，否则 test ⑦ 败。Q134 §3 提及未给机制。
3.【中】守卫层级：互斥+conv 守卫 Q134 放 CLI main()，API（ab+a/b 同给、a+conv）仍静默违 fail-closed；建议下沉 compile_model 或 lead 明确 CLI-only。
4.【中】B 一致覆盖 mapping：_resolve_from_mapping:562-590 仅返 packed，m8n_inputs={a,b} b≠init 现无检查；test ⑯ 仅 CLI。需明确 mapping 是否同查。
## 对 beam 提醒/最易漏
- 最易漏=must-fix 2（非有限被 E_INTERNAL 吞），次之退码 1vs2。
- CLI 文件解析用显式 "<f4"(LE) 勿 native；A=256/B=16384/ab=32768 尺寸校验含期望/实际字节。
- _resolve 需增返 source/b_source 供 m8n_input 扩展（现 2-tuple）。
- ValueError→XmnpuError 须区分非有限 vs dtype/shape（test:732 f64 是 dtype 错勿标 NONFINITE）。
- input.bin 与 run_reference 同用 _m8n_ab_bytes(918) 天然同字节；bundle 不含 input.bin（仅拷 plan 引用 ELF/consts）。
- 建议项：清死代码（cf/cf2、if False else）、_extract_m8n_b dtype 校验、input.bin 原子/覆盖测试、analyze_only 忽略测试。
Blocker：无。新码 2 个+B 不一致=错误为设计决定，需 lead/beam 确认（Q134 §5 已列）。
