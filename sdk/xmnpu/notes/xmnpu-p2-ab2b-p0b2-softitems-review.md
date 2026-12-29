# P2-AB2b-P0-B2' 软项复核（Q115，主机只读）
复核：local-qwen4-p0b2-softitems（只读；未触设备/未跑 adb/NPU/未改代码/未 push）。基线 780dfc6，分支 qwen/p2-ab2b-p0b2-softitems。依据 Q113（notes/xmnpu-p2-ab2b-p0b2-final-review.md）。离线测试复跑 39/39 OK（tools/test_xmnpu_p2_tma_probe_p0b2.py，18.5s）。
## 结论
五个软项均属实，无硬阻塞，不影响设备窗前提（Q113 PASS 条件成立）。box2_spill 是唯一实质测试缺口；all_match 为诊断字段无影响；旧文案/旧 SHA/旧产物属文档层。补测可提前做（只改测试文件不改 plan SHA）；文案+pin 建议设备窗后统一修。
## a. 测试缺口与最小补测
优先级（run.py:429-441）garbage→short→rows01_mismatch→missing→box2_spill→no_extra_write。现有用例（test:421-461）rows2..7 全 sentinel/全零，凡 rows2..7 非 sentinel 时 rows0..1 必非 H1 → 总体 box2_spill 分支（run.py:438-439）从未触达。未覆盖：rows0..1 sentinel_row（run.py:364-365）、rows2..7 NaN/Inf 子支（run.py:352-353，与 else 同标签）、总体 missing_row（run.py:436-437，got≠None 时 short 优先故死支）。
最小补测（纯 classify_output/compare_output 单测，不触 emit/plan/产物→plan SHA 不变，仅改 tools/test_xmnpu_p2_tma_probe_p0b2.py）：
1) 单字节 spill：got=expected+0x55*12288，offset 4096（row2 首字节）翻转 1 字节 → classification=box2_spill、ok=False、cbox2_proven/production_ready=False、spill_rows=[2]、rows2_7_sentinel=False、all_match=False、box2_effect="spill"。
2) row2 NaN：struct.pack_into("<f",…,4096,nan) → box2_spill（触 run.py:352-353）、nan_count=1。
3) 优先级：rows0..1=H1+row2 spill→box2_spill；rows0..1 非 H1+row2 spill→rows01_mismatch（spill 低优先，spill_rows 仍记录）；截断 <16384+row2 spill→short_output。
## b. all_match
run.py:425-426 计算、:445 返回；run_once 不消费（只读 rows/classification/spill_rows/rows01_exact/rows2_7_sentinel 于 :682-692；match 来自 compare_output :699-700）。误用可能：rows0..1 全 sentinel→sentinel_row（不计入任何异常）→all_match=True 但 classification=rows01_mismatch（fail-closed）。p0b2 测试不断言 all_match；兄弟 runner（w4b_lite_run.py:405 / p0d_b8_run.py:431）消费它做分类但合同不同（无 sentinel 行）。建议：保留为诊断字段并收紧含 rows01_exact（一行），或删除/重命名；勿让 run_once 消费。
## c. 注释行与 plan SHA
gen_probe_p0b2_plan（probe:918-924）=*P0B2_COMMENT_LINES+缓冲行+node 行；plan_sha=_sha(plan.encode())（probe:1049）。改 P0B2_COMMENT_LINES 必改 plan SHA → 须同步重 emit 并重 pin P0B2_PLAN_SHA256（probe:81）、AB2B_P0B2_PLAN_SHA256（guard.py:8612）、PINNED（run.py:90-91）、meta.plan_sha256、SHA256SUMS。实证：磁盘旧 xkg=c5bf499b（1045B）vs 现行 pin fc939bff（1024B），差 21B＝末注释行 "marker P2-AB2b-P0B2; " 前缀（旧 xkg:6 有、现行 probe:248-249 无）。docstring（probe:2/11-13、run.py:3、guard.py:14625/14628）不入 plan 文本/meta、不改 SHA；guard 未绑定 probe 脚本自身 SHA。建议：设备窗前勿改 plan 注释（会失效已 pin 的 fc939bff）；设备窗后统一修注释+docstring 并重 emit+重 pin。
## d. 旧文案/旧 SHA/旧产物精确位置
probe:2 "B box rows=2"；probe:11-13 "B box2…[0x8000,0x9000)"；probe:237 "B-box2"；probe:241-243 "B box2…[0x8000,0x9000)"（入 plan）。run.py:3 "B box rows=2"。guard.py:14625 docstring 误标 "P2-AB2b-P0D-B8"、:14628 "new plan b1ac99de"（应为 P0B2/fc939bff；真 P0D-B8 函数在 guard.py:13537）。implementation.md:6 旧 plan SHA c5bf499b（现行 fc939bff）；:18 旧 B 窗 [0x8000,0x9000)（现行 [0x8000,0xC000)，安全结论不变）。Q113④：lead 所引 "xkg 1045/meta 27910"＝磁盘旧产物尺寸（实测 xkg 1045B/c5bf499b、meta.json 27910B/b9a7e660、SHA256SUMS 485B/e2413ec6）；现行 PINNED=1024/26776（run.py:90-97）与 lead SHA 规格 fc939bff/f79096e7 一致。磁盘产物属 c5bf499b 时代，设备窗前必须重 emit（preflight fail-closed；worktree 无 artifacts，artifacts/ 被 gitignore）。注：probe:138/435 "B P3 box rows=2 / 源行 d..d+1" 正确（P3=512,2,1,1），非旧文案。设备窗前：不改 plan 注释；实现笔记可与产物对齐（文档层，本任务只读仅建议）。
## e. 其他分类/比较逻辑
无误判/漏判（ok 恒 fail-closed）。compare_output（run.py:457-464）与分类一致：match=True ⟺ no_extra_write；ok=True 仅 no_extra_write。小瑕疵（诊断层，不影响 ok/FROZEN）：① 总体 missing_row 死支；② pull 失败（got=None）标 oob_hang 但 failed_at="pull"（run.py:681-683/758-761）可区分；③ 输出 >16384B→classification 可能 no_extra_write 但 match=False（size 门）→ok=False，output_size_ok 已记录（run.py:677/764-770）。均 fail-closed，无假 PASS。
## 设备窗前必须/不应做
必须：重 emit 产物（磁盘旧版）；持锁/timeout/boot_id/runner SHA 门（run_once 已强制）。不应：改 plan 注释/P0B2_COMMENT_LINES（会改 plan SHA 失效 pin）；触设备/代码/guard/阈值。建议（可提前，不改 SHA）：补 box2_spill 单测（a）；修实现笔记（d）。建议（设备窗后）：统一修文案+docstring+重 emit+重 pin。
## 阻塞
无。