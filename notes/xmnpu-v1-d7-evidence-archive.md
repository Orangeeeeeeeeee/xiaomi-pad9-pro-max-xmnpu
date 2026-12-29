# xmnpu v1.0 D7 小体积证据 JSON 归档（AB2b 窗 + D3 A/B 小报告）

> 基线 main `ad708ec`（branch `qwen/v1-d7-archive`）；用户 m06165 D7 决定：提交小体积报告 JSON，其余保持 ignored。
> 提案：`notes/xmnpu-v1-evidence-archive-proposal.md`（Q80）。本任务主机只读/复制，未触设备/adb/NPU、未改代码/工具/guard/阈值/AGENTS/roadmap/验收/SDK、未 push、未改 `.gitignore`。

## AB2b 选入清单（9 个 result.json，共 67,860 字节，均 cmp 与主仓一致、SHA 三方核对一致）

| id | 字节 | evidence_time | state（摘自 result.json，未改写） |
|---|---|---|---|
| ab2b_b8_evidence_20261228_225426 | 4,138 | 20261228_225426 | ok=true, match=true（无 classification 字段） |
| ab2b_m8n_evidence_20261229_004200 | 5,392 | 20261229_004200 | ok=true, match=true（无 classification 字段） |
| ab2b_w2_evidence_20261229_011000 | 5,909 | 20261229_011000 | ok=false, match=false, failed_at=compare（output mismatch） |
| ab2b_w3_evidence_20261229_020500 | 6,993 | 20261229_020500 | ok=true, match=true, classification=both_shift_plus1 |
| ab2b_w4a_evidence_20261229_031000 | 9,958 | 20261229_031000 | ok=true, match=true, classification=h1_exact |
| ab2b_p0d_evidence_20261229_120000 | 8,424 | 20261229_120000 | ok=true, match=true, classification=h1_exact |
| ab2b_p0a_v1_evidence_20261229_120500 | 9,816 | 20261229_120500 | ok=false, match=false, classification=garbage_or_nan, failed_at=compare |
| ab2b_dispatch4_evidence_20261229_191956 | 5,376 | 20261229_191956（目录名；result 无 timestamp/ok 字段） | classification=dispatch_rows_ok, all_match=true |
| evidence_tma_probe_ab2b_p0b2_20261229_163747 | 11,854 | 20261229_163747 | ok=false, match=false, classification=box2_spill, failed_at=compare |

完整 SHA-256 见 `models/reports/evidence_archive_20261229/manifest.json`。归档路径：`models/reports/evidence_archive_20261229/ab2b/<原证据目录名>.result.json`（保留原字节）。

## 排除项与原因

- 各 evidence 目录内非 JSON / 大文件：`out.bin`(16KB)、`expected.bin`、`guard_summary.txt`、`runner.txt`、`FROZEN.json`、`sha256sums.txt`、run 脚本、health json —— 按 D7 只选 result.json，其余保持 ignored。
- `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w2_20261229_011000/result.json`：与 `qa/ab2b_w2` SHA 完全相同（`260f7758…`），重复，跳过。
- `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0b_20261229_135624/result.json`（P0-B cbox2，garbage_or_nan，9,260B）：lead 清单未列，本次未选入；如需可后续补。
- lead 提示中的 `ab2b_p0b2_evidence_20261229_163747` 目录名不存在；实际路径为 `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0b2_20261229_163747`（已核对并选入）。
- 其他 artifacts（device_rerun、gemm_oc、flatten/batch、QA results.json、tma_probe_a）：不属本次 AB2b 小报告范围，保持 ignored。

## D3 A/B 小报告（R155 补入；5 个 JSON，共 133,015 字节）

- 来源 `artifacts/xmnpu/perf_ab_d3_window/reports/`（ds `9b67a7f` 单窗，ignored）：归档到 `models/reports/evidence_archive_20261229/perf_ab_d3/`：`d3_window_summary.json`(28,779B)、`d3_stats.json`(52,326B)、`pair1.json`(17,301B)、`pair2.json`(17,274B)、`pair3.json`(17,335B)。
- manifest 追加 5 项（SHA-256/bytes/source/archived/state）；总计 14 项、200,875 字节；其余原始日志/out/expected/设备二进制仍 ignored。
- 状态：PASS（8 run；输出 sha 全同；median total +3.03% 噪声级；验收 3 仍 PARTIAL，不改判）；A/B 结果以 `notes/xmnpu-v1-perf-ab-d3-window-result.md` 为准。

## 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
# 核对主仓源文件 SHA（只读）
sha256sum artifacts/xmnpu/qa/ab2b_*/result.json \
  artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0b2_20261229_163747/result.json
# 核对归档与 manifest 一致
tools/mlvenv/bin/python -c "import json,hashlib;m=json.load(open('.worktrees/qwen_v1_d7_archive/models/reports/evidence_archive_20261229/manifest.json'));[print(e['id'],hashlib.sha256(open('.worktrees/qwen_v1_d7_archive/'+e['archived_path'],'rb').read()).hexdigest()==e['sha256']) for e in m['items']]"
```

## 边界

未改 `.gitignore`；未触设备/adb/NPU；未 push；未改其他文件/SDK/工具；worktree 仅新增 `models/reports/evidence_archive_20261229/`（9 JSON + manifest）与本笔记。原始证据/大二进制仍 ignored，manifest 指向主仓 ignored 路径。
