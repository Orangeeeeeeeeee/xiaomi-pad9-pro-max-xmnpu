# P2-AB2b-P0-B2' 最终复核（c09c394，主机只读）

复核：local-qwen4-p0b2-final-review（Qwen 只读；未触设备/未跑 adb/NPU/未改代码/未 push）。基线 c09c394，分支 qwen/p2-ab2b-p0b2-final-review。依据 Q106 fce7165 / Q107 1614d4e / Q108 a5b0bca 与 lead 新规格。

## 结论
**PASS（条件）**：c09c394 可进入 R139/单窗设备探针；代码/合同/guard/测试均正确，无硬阻塞。操作前提：设备窗前必须重新 emit 产物（磁盘 artifacts 为旧版，preflight fail-closed 会拒绝 --run）。软项见下，建议后续修。

## 逐项发现（a–e）
a. SHA/几何：emit 实测 ELF 2696/9bda4e7d、input 32768/ed132985、expected 4096/a3521e7e、plan 1024/fc939bff、meta 26776/f79096e7、SUMS 485/398f3522 ＝ lead 规格 ＝ run.py:87-100 PINNED。plan 可执行行 A box1[512,1,1]/[512,1,1,1]、B box8[512,8,1]/[512,8,1,1]、C box2[512,2,1]/[512,2,1,1]、`buf c 16384 out`、dispatch=2、K=2、shared=0x20000（xkg:7-11；meta box_rows={a:1,b:8,c:2}）。窗 A[0,0x800)/C[0x4000,0x4800)/B[0x8000,0xC000) 不重叠（guard.py:14704-14708）；B 最大读 row2 末 0x9800≤0xC000（guard.py:14719-14726）；C 最坏写 0x6000<C 分配 0x8000 且<B 窗（guard.py:15910-15917）；声明窗超 0x1800。B 已改回 box8/0xC000，可执行行无旧 box2/0x9000 残留。
b. sentinel 可见性：runner parse_init "out"→2（xmnpu_kgraph_run.cpp:412-418）；alloc_buffer init==2→memset(b.cpu,0x55) 且 mem_cache_start/end 包裹（:518/:522-523/:526），plan 解析期（launch 前）执行；单发路径无 reset_buf（仅 selftest:1361-1465、reuse:3147），in-file 只写 ab（c 不在 g_in_files），compare 读 out.bin 不读 C 原值。`buf c 16384 out` 确取代 zero。Q107 结论（runner 412-418/495-543/518/522-526）在 c09c394 仍成立（runner 未改）。
c. 分类/ok：classify_output（run.py:379-454）优先级 garbage→short→rows01_mismatch→missing→box2_spill→no_extra_write；rows0..1 严格 H1（h1_exact），rows2..7 全 0x55→no_extra_write，任一非 0x55（含 NaN/Inf，记 nan_count/inf_count/sha256/lane）→box2_spill；rows0..1 mismatch/missing/NaN/Inf→fail-closed。ok=True 仅当 compare_output（run.py:457-464：16384B+rows0..1==H1+rows2..7 全 sentinel）＝恰 no_extra_write；box2_spill→ok=False。cbox2_proven/production_ready 恒 False（run.py:549/552/693-694）。C box1 行为（row1 未写）→rows01_mismatch fail-closed；NaN row2→box2_spill，均不误判。ok/classification/production_ready/cbox2_proven/box2_effect/box2_evidence 字段齐备。
d. guard：新增不可 waive 的 PLAN_AB2B_P0B2_*（guard.py:14619+ 函数、:15917 调用、:8612-8641 常量）覆盖 B box8/窗0xC000/P3、C box2、C 窗未改、布局恰 5 语义行（无旧 box2 残留）、最坏写≤C 分配、窗超限静态检查，全 hard。实测 strict PASS errors=0 waived=12（既有 ELF ISA 政策豁免 ISA_CTRL_UNVERIFIED×2+ISA_SYNC_UNVERIFIED×10，绑定冻结 ELF 9bda4e7d），--no-waiver FAIL 12（rc=1）——语义保持、无新 waive 掩盖。diff 仅 3 处，未误改 P0-D/W4b/QA（test_old_contracts_untouched 过）。
e. 测试：独立复跑 39/39 OK（tools/test_xmnpu_p2_tma_probe_p0b2.py）。pins 自洽（xkg 1024/meta 26776/SUMS 485 ＝ PINNED ＝ emit）；dry-run 自包含无 adb（test_runner_dry_run_no_device_no_evidence）；无旧断言（guard 负例强制 B box8）。覆盖 no_extra_write/rows01_mismatch/garbage_or_nan(NaN)/short/oob_hang/lock91-93/SHA gate/health/boot_id/transition/mkdir 碰撞。**缺口：box2_spill 分类路径未单测**（所有用例 rows2..7 均 sentinel，spill_byte 分支未触达）。

## 硬阻塞（必须修）
无。

## 软项（文档/后续）
1. plan 注释行及 probe/run/guard docstring 残留旧 "B box2/[0x8000,0x9000)" 文案（xkg:1/3；probe:2/11-13/237-250；run:3；guard.py:14619 docstring 误标 P0D/b1ac99de）——修 P0B2_COMMENT_LINES 需重生成（plan SHA 会变，须同步 pin）。2. box2_spill 未单测——建议补 rows2..7 非 sentinel 用例。3. all_match 诊断字段（run.py:425）在 rows0..1 全 sentinel 时可能 True，但未被 run_once 消费（result["match"] 来自 compare_output），无影响。4. lead 任务 item(e) 所引 "xkg 1045/meta 27910" 为旧产物尺寸；现行代码/emit 为 1024/26776（与 lead 自己的 SHA 规格 fc939bff/f79096e7 一致）——请 lead 核对口径。5. 树内实现笔记 notes/xmnpu-p2-ab2b-p0b2-implementation.md 仍引旧 plan SHA c5bf499b（文档过期）。

## 设备窗前提（run_once 已强制）
boot_id==SD.EXPECTED_BOOT_ID（run.py:591）；锁内 runner SHA256 校验 6cccfb7a…（run.py:76-77，missing/mismatch fail-closed :741-751）；flock .devlock（RC 91/92）+cd（93）；timeout 30s（run.py:62）；health_before/after+boot_id/root/transition（:581-596/701-712）；mkdir 唯一时间戳目录、cleanup 仅前缀校验（:598-605/782-785）；attempts=1、retry/variant_switch=False（:525-527/629）；失败写 FROZEN.json 不重试（:805-815）。

## P0-B2' 预期结果分类
预期成功＝no_extra_write（rows0..1==H1 且 rows2..7 全 0x55，ok=True 仅探针级）；box2_spill/rows01_mismatch/garbage_or_nan/zero_row/missing_row/short_output/oob_hang 均 fail-closed（ok=False）。**明确：no_extra_write 不得当作 C box2 已证——cbox2_proven=false、production_ready=false 恒成立；C box2 需后续独立证据。**