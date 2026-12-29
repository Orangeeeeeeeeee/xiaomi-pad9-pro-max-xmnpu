# P2-AB2b-P0-B2' Q116 补测复核（Q117，主机只读）
复核：local-qwen4-q116-tests-review（只读；未触设备/未跑 adb/NPU/未改代码/未 push）。基线 8b19c43，分支 qwen/p2-ab2b-q116-tests-review。
## 结论：PASS — 5 新用例全部触达 Q115 §a 缺口，断言与合同一致，无错误/宽松断言；设备窗前无需再补测。
## 5 用例逐项核对
1. 单字节 spill（test:474-493）：触达 run.py:438-439 box2_spill 总体分支；classification/spill_rows=[2]/rows2_7_sentinel=False/rows01_exact=True/rows[2]=spill_byte/rows[3..7]=sentinel_row/compare_output=False 均与代码一致。
2. 端到端 spill（test:495-515）：mocked run_once → ok=False/failed_at=compare/classification=box2_spill/box2_effect=spill/cbox2_proven=production_ready=False/FROZEN.json 存在；对照 run.py:683-700/805-815 字段逐一核对无误。
3. row2 NaN（test:517-531）：触达 run.py:352-353 NaN/Inf 子支，nan_count=1、spill_byte、总体 box2_spill；断言正确。
4. 优先级（test:533-553）：row0 翻转+row2 spill→rows01_mismatch（:435 优先于 :438），spill_rows 仍记录；截断 6144B（row2 半 sentinel 半零）→short_output（:433 优先），missing_rows=[3..7]、spill_rows=[2]、all_match=False；断言正确。
5. rows0..1 sentinel（test:555-567）：触达 run.py:364-365；总体 rows01_mismatch（fail-closed）、compare_output=False；all_match=True 为 Q115 §b 诊断 quirk，已注释标明；run_once 不消费 all_match（:682-700），无假 PASS 风险。若日后收紧 all_match（§b 建议）需同步更新此断言。
## 证据
- 独立复跑（主仓 venv，TMPDIR=/vol1）：Ran 44 tests in 17.5s — OK（39 旧 + 5 新，无回归）。
- plan/meta SHA 不变：Q116 仅改测试文件（git show --stat：1 file +96，不触 PINNED/emit/guard）；直接 emit 抽查 xkg=fc939bff…、meta.json=f79096e7…，与 PINNED（run.py:91/97）、probe:81-82、guard:8612 一致；test_runner_pins_match_emitted_artifacts 通过。临时产物已清理，未写仓库 artifacts。
## 遗留（均低优先、fail-closed 无假 PASS）
- pull 失败路径无测试：runner OK+pull 失败→classification=oob_hang 但 failed_at=pull（run.py:758-761）；建议补 1 用例（_ok_adb 不带 pulled）。
- 超长输出（>16384B）无测试：classification 可为 no_extra_write 但 match=False（size 门 run.py:677/699）；建议补 1 用例钉住 ok=False/output_size_ok=False。
- missing_row 总体死支（run.py:436-437）：got≠None 时 short 优先故不可达；无需测试，可留作防御或后续删除。
## 阻塞
无。