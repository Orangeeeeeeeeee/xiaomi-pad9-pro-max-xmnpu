# P4 健壮性 F1 独立复核（Round 23，task-26）

- 复核者：kc-guard3
- 日期：2026-12-24（Asia/Shanghai）
- 范围：`tools/xmnpu_compile.py`（自动分段 `segmentation.json`、CLI `out_dir/compile_report.json`、`_emit_report_error`）、`tools/test_xmnpu_robustness.py`、`tools/test_xmnpu_compile.py`
- 方式：只读代码审查 + 主机 CLI/API 复现；**未触 adb/设备/runner、未改其他文件、未 commit**。仓库内本轮唯一写入为本 note。
- 结论：**PASS（无阻断问题）**。自动分段摘要和 `out_dir/compile_report.json` 写失败均已变为 `E_REPORT`，`--json`/文本输出路径正确，既有测试无回归。发现均为非阻断的遗留/可补强项，见 §5。

## 1. 被审文件 SHA256

| 文件 | SHA256 |
|---|---|
| `tools/xmnpu_compile.py` | `824dc0b4eccd79968be9d31f554b96a9ceadd9624363b33ac6081f8ac5f9e39c` |
| `tools/test_xmnpu_robustness.py` | `3575c99885ff8fed78a6f99343f6e24a06f7501e9da0014ce4e30935eb999b01` |
| `tools/test_xmnpu_compile.py` | `c5d324af767a6379a39a8af7e55b9ab5a9ab6699cb0aebb5e0a75b0a8c2e1d03` |

`git diff --check` 为空。复核开始时工作区仅有上述 3 个目标文件为 modified；复核结束时另见 `models/reports/p4_robustness.json` 为 modified（39→40 用例，mtime 晚于本复核；该文件不是本轮请求范围，也不是本代理写入，详见 §5 F4）。

## 2. 实际运行命令与结果

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python -m py_compile \
  tools/xmnpu_compile.py tools/test_xmnpu_robustness.py tools/test_xmnpu_compile.py
# rc=0，无输出

tools/mlvenv/bin/python tools/test_xmnpu_compile.py
# SUMMARY 30 passed, 0 failed
# 包含 api_segment_report_dir、api_segmentation_summary_dir

tools/mlvenv/bin/python tools/test_xmnpu_robustness.py --no-write
# robustness: 40/40 PASS
# 包含新增 compile_report_path_is_directory；fuzz 仍为 15/15

tools/mlvenv/bin/python tools/test_xmnpu_ir.py
# 34/34 passed（额外回归，非本轮要求）
```

- `test_xmnpu_compile.py` 唯一 stderr 为既有 graph compiler matmul RuntimeWarning（`tools/xmnpu_graph_compiler.py:211`），非本轮新增失败。
- 全部为 host-only 测试；未调用 adb/su/runner，未使用设备。

## 3. 独立复现（不依赖作者新增测试断言）

在 `/tmp` 生成一个合法 `Add` ONNX（`[1,16,8,8]`，opset 13）后：

### 3.1 `--out/compile_report.json` 写失败

```bash
mkdir -p /tmp/r23_out /tmp/r23_out/compile_report.json
tools/mlvenv/bin/python tools/xmnpu_compile.py /tmp/r23_add.onnx \
  --precision f16 --out /tmp/r23_out --json
```

- JSON 模式：rc=2，stderr 为空；stdout 可解析，`error.code="E_REPORT"`，`error` 键仅 `code`/`message`，无 `node/op/hint: null`。
- 无 `--json`：rc=2，stdout 为空，stderr 首行为
  `[E_REPORT] cannot write compile report '.../compile_report.json': [Errno 21] Is a directory...`。
- 实现位置：`tools/xmnpu_compile.py:1131-1140`（`compile_report` 失败调用 `_emit_report_error`），helper 在 `:981-987`。

### 3.2 自动分段 `segmentation.json` 写失败

```bash
mkdir -p /tmp/r23_seg /tmp/r23_seg/segmentation.json
tools/mlvenv/bin/python tools/xmnpu_compile.py /tmp/r23_add.onnx \
  --precision f16 --out /tmp/r23_seg --split-nodes 1 --json
```

- `--split-nodes 1` 强制触发自动分段，真实经过 `compute_plan_segmentation`，未 monkeypatch。
- JSON 模式：rc=2，stderr 为空，`error.code="E_REPORT"`，无 null 可选字段。
- 无 `--json`：rc=2，stdout 为空，stderr 首行为
  `[E_REPORT] cannot write segmentation summary '.../segmentation.json': [Errno 21] Is a directory...`。
- 实现位置：`tools/xmnpu_compile.py:716-724`；错误由 `main` 的 `except XmnpuError`（`:1101-1114`）输出。
- 另测 `--report <目录>` 的非 JSON 模式：rc=2、stdout 空、stderr 为 `[E_REPORT] cannot write report ...`；与 `_emit_report_error` 行为一致。

### 3.3 API 错误语义

- `compile_model(..., out_dir=<...>)` 在自动分段摘要写失败时抛 `XmnpuError("E_REPORT", ...)`；作者新测试 `api_segmentation_summary_dir`（`tools/test_xmnpu_compile.py:220-237`）通过。
- 既有 `segment_report=<目录>` 抛 typed `E_REPORT` 的用例仍通过（`tools/test_xmnpu_compile.py:210-218`）。

## 4. 代码审查结论

- `compile_model` 自动分段路径（`tools/xmnpu_compile.py:712-724`）：仅当 `segmentation["triggered"] and out_dir and emit_plan` 时写 `segmentation.json`；`OSError` 现在包装为 `E_REPORT`，消息保留路径和原因，并 `from exc` 保留异常链。
- CLI 报告错误统一 helper（`:981-987`）：`--json` 将 `err.to_dict()` 打到 stdout；文本模式用 `err.format()` 打到 stderr；返回 `EXIT_ERROR`。`--report` 成功落盘失败（`:1123-1130`）和 `out_dir/compile_report.json` 失败（`:1131-1140`）都使用该 helper。
- `--segment-report`/自动分段失败经 `main` 的 `except XmnpuError`（`:1101-1114`）输出；与 helper 的 JSON/文本结果一致（实测均为 rc=2、E_REPORT）。当前这两条打印路径存在轻微重复，但不是行为缺陷。
- 未发现新的 `E_INTERNAL`：`tools/xmnpu_compile.py` 的通用 `except Exception` 仍在 `:1115-1121`，不是报告路径。
- 错误 JSON 仍沿用上轮的可选字段语义：无 `node/op/hint` 时省略，不产生 null。`test_xmnpu_robustness` 的 `no_null_optional_error_fields` 检查继续通过。

## 5. 非阻断发现/备注

### F1（既有遗留，非本轮）编译错误路径的 `--report` 写入仍吞 OSError

- 位置：`tools/xmnpu_compile.py:1108-1113`。
- 当 `compile_model` 抛出 `XmnpuError`（包括自动分段 `E_REPORT`）且同时给了 `--report <目录>` 时，主错误仍正确打印/返回 E_REPORT，但把错误报告写入该目录的 `OSError` 被 `pass` 吞掉。此行为在 Round 22 已记录，本轮未改，不影响主错误语义。
- 最小后续修法：在该分支同样调用 `_emit_report_error` 或至少输出二级告警；建议加一个 `--report <目录>` + 编译错误的非 JSON/JSON 用例。

### F2（观察）自动分段失败时 `out_dir` 可能是部分产物目录

- 自动分段摘要在 `tools/xmnpu_compile.py:716-724` 写入；此前 `ir_v2.json` 已在 `:548-550` 写入，之后才写 `plan.xkg`/ELF（`:789+`）。因此摘要失败抛 `E_REPORT` 时，调用方可能看到 `ir_v2.json` 等部分产物，但不会得到完整 plan。
- 这与“报告写完再返回”的既有顺序有关，不是新增崩溃；建议调用方将 `E_REPORT` 的 `--out` 目录视为不完整。若要求原子输出，可后续增加临时目录/回滚策略。

### F3（测试补强建议）新增报告用例只覆盖 JSON

- 新增 `compile_report_path_is_directory`（`tools/test_xmnpu_robustness.py:306-309`）和 `api_segmentation_summary_dir`（`tools/test_xmnpu_compile.py:220-237`）均验证 JSON/typed API；文本模式（stdout 空、stderr `[E_REPORT]`）由本次手动复现覆盖，但未加入 40 例自动化矩阵。建议后续各补 1 个非 JSON case。

### F4（工作区状态备注）`models/reports/p4_robustness.json` 不是本轮产物

- 复核期间该 tracked 文件从 39 例变为 40 例（mtime 2026-12-24 16:35:07，晚于本代理的测试启动）；本代理的 robustness 命令带 `--no-write`，代码确认 `tools/test_xmnpu_robustness.py:366` 会跳过写入。该文件应属于 lead/其他代理的并发更新，请登记归属；本代理未修改它。

## 6. 回归/安全结论

- 三个目标文件的所有请求测试通过：`test_xmnpu_compile.py` **30/30**，`test_xmnpu_robustness.py --no-write` **40/40**；额外 `test_xmnpu_ir.py` **34/34**。
- `compile_report.json` 和自动分段 `segmentation.json` 的 OSError 已统一映射为 `E_REPORT`，JSON/非 JSON 输出、非零退出码、无 traceback 均验证；既有 `--report`/`--segment-report` 错误路径未回归。
- 无设备访问、无 adb/su/runner；无 commit。除本 note 外，本代理未写入仓库文件。
