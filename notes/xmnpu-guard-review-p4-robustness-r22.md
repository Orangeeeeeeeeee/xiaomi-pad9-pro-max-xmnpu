# P4 健壮性补丁独立复核（Round 22，task-25）

- 复核者：kc-guard3
- 复核日期：2026-12-24（Asia/Shanghai）
- 范围：`tools/xmnpu_compile.py`、`tools/xmnpu_ir.py`、`tools/test_xmnpu_robustness.py`，以及 lead 随后补充的 `tools/test_xmnpu_compile.py`（`api_segment_report_dir` 用例）
- 方式：只读代码审查 + 主机命令/临时目录复现；**未修改生产代码、未触 adb/设备、未 commit**。仓库内唯一新增文件为本 note。
- 结论：**PASS（无阻断问题）**。已要求的错误分类、错误 JSON 省略 null、39 例健壮性矩阵与 29 例编译测试均通过。另有若干非阻断的遗留/建议点（见 §5）。

## 1. 被审文件与 SHA256

| 文件 | SHA256 | 本轮改动 |
|---|---|---|
| `tools/xmnpu_compile.py` | `c303dddde70bc09594c6a41248039b61d82088b8f56229a048b94c4cb158b07c` | segment report OSError→`E_REPORT`；`--report` 失败输出 `E_REPORT`（`--json` 到 stdout） |
| `tools/xmnpu_ir.py` | `94b02f2d0534250ffbe6c285131108aa62df1847fab1de620ebc18311608c70e` | `Diagnostic`/`XmnpuError.to_dict()` 仅在非 None 时输出 `node/op/hint` |
| `tools/test_xmnpu_robustness.py` | `ba2a3cd13a3901c708e056b3c8e517fedea446c5772e1fa737abaed31814b1ee` | report/segment report 目录 `E_REPORT`；15 例确定性 ONNX 变异；总 39 例 |
| `tools/test_xmnpu_compile.py` | `226738503e5d53546adc13f76fd5ad25b1085d50923ccdcc2b914fa066bef77a` | 新增 API `api_segment_report_dir`（29/29） |

`git diff --check` 无输出；`git status --short` 仅上述 4 个修改文件（加上本 note 的未跟踪状态），未触碰其他文件、未 commit。

## 2. 实际运行命令与结果

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python -m py_compile \
  tools/xmnpu_compile.py tools/xmnpu_ir.py \
  tools/test_xmnpu_robustness.py tools/test_xmnpu_compile.py
# 结果：rc=0，无输出

tools/mlvenv/bin/python tools/test_xmnpu_compile.py
# 结果：SUMMARY 29 passed, 0 failed；包含 api_segment_report_dir。
# 唯一 stderr 为既有 graph compiler matmul RuntimeWarning，非本轮新增/失败。

tools/mlvenv/bin/python tools/test_xmnpu_ir.py
# 结果：34/34 passed in 5.71s, 0 failed

tools/mlvenv/bin/python tools/test_xmnpu_robustness.py --no-write
# 结果：robustness: 39/39 PASS
# 39 = 24 个负例（含 report_path_is_directory、segment_report_path_is_directory）
#      + 15 个 fuzz（5 个结构性变异 + 10 个字节翻转）
```

fuzz 15 例实际输出均为 `rc=2`、JSON 可解析、无 traceback、错误码 `E_*`、diagnostics 非空：
`trunc_50`、`trunc_75`、`drop_last_byte`、`append_ff16`、`append_zero32`、
`flip_0_55`、`flip_1_53`、`flip_2_49`、`flip_3_32`、`flip_4_53`、`flip_5_32`、
`flip_6_23`、`flip_7_43`、`flip_8_19`、`flip_9_52`。种子为 `0x584D4E5055`，代码位置
`tools/test_xmnpu_robustness.py:312-336`。

## 3. 独立验证（不依赖作者测试断言）

### 3.1 E_REPORT 行为

使用临时目录中的合法 Add ONNX（并保持仓库无写入）：

| 场景 | 实际结果 |
|---|---|
| `--report <目录> --json` | rc=2；stdout 为可解析 JSON；`error.code="E_REPORT"`；`error` 键仅 `code`/`message`；`diagnostics` 同样无 `node/op/hint` null；stderr 为空 |
| `--report <目录>`（无 `--json`） | rc=2；stderr 为 `[E_REPORT] cannot write report ... Is a directory`；stdout 为空 |
| `--segment-report <目录> --json` | rc=2；stdout JSON；`error.code="E_REPORT"`；无 null 可选字段；stderr 为空 |
| `--report <文件>` 成功路径 | rc=0；报告文件实际落盘；无 `E_REPORT` |
| `compile_model(..., segment_report=<目录>)` | 抛 typed `XmnpuError`，`exc.code="E_REPORT"`（`test_xmnpu_compile.py:210-218` 实测通过） |
| 非法 ONNX + `--report <目录> --json` | rc=2；主错误仍为 `E_MODEL_PARSE`，`error.hint` 保留（非 null）；report 写失败被该错误分支吞掉（见 §5 F1） |

关键实现位置：
- 模块 API segment report：`tools/xmnpu_compile.py:724-733`
- `--report` 成功落盘失败：`tools/xmnpu_compile.py:1113-1123`
- `--report` 在编译错误路径的落盘：`tools/xmnpu_compile.py:1098-1103`
- out_dir `compile_report.json` 落盘：`tools/xmnpu_compile.py:1124-1129`
- out_dir `segmentation.json` 落盘：`tools/xmnpu_compile.py:718-723`

### 3.2 错误 JSON 的可选字段

直接构造对象验证（不经过 CLI）：

```text
Diagnostic("E_X","m").to_dict()                         -> {"code":"E_X","message":"m"}
Diagnostic(...,node="n",op="Add",hint="h").to_dict()    -> 三个可选值均保留
XmnpuError("E_X","m").to_dict()                         -> error 仅 code/message；diagnostics 同形
XmnpuError(...,node="n",op="Add",hint="h").to_dict()    -> error/diagnostics 均保留 node/op/hint
```

- 保留字段时无丢失；缺失字段不再序列化为 `null`。
- 对合法 Add 的 `--analyze-only --json`、合法编译 `--json` 递归扫描，未发现 `node/op/hint: null`。
- 既有测试未因删除 null 键失败；`test_xmnpu_ir.py` 34/34、`test_xmnpu_compile.py` 29/29 均通过。
- 兼容性边界：这是**有意的 JSON 形状变化**（从“始终存在但可能为 null”变为“可选省略”）。仓库内未找到对这些可选键做无条件下标访问的消费者；`tools/test_xmnpu_convtranspose.py:179` 使用 `err.get("node")` 的写法可兼容。外部严格 schema 消费者需同步更新，详见 §5 F2。

### 3.3 错误码/报告路径检查

- `grep E_INTERNAL` 显示 `tools/xmnpu_compile.py` 中仅 `:1105-1106` 的通用异常兜底仍产生 `E_INTERNAL`；该路径不是 report 写入失败路径。
- `--report` 与 `--segment-report` 的 OSError 已全部改为 `E_REPORT`（`:1117-1123`、`:724-733`）。
- `E_REPORT` 未加入 `tools/xmnpu_ir.py:223-236` 的 `DIAGNOSTIC_CODES`；`E_INTERNAL` 同样未加入，属于 CLI/报告层错误码。当前 `test_xmnpu_passes.py:1141` 的 known 集合只约束 passes 诊断，未被本补丁触发。建议文档明确它是 CLI/报告层 code（见 §5 F3）。
- 旧说明仍写 `E_INTERNAL` 与 `E_REPORT_IO`：`notes/xmnpu-p4-robustness.md:18, 26, 38-40`、`notes/xmnpu-v1-acceptance.md:583`。本次只读审查不修改这些文件；需 lead/owner 后续同步。

## 4. fuzz 断言与误报评估

- 15 个变异均由固定 `random.Random(0x584D4E5055)` 生成（`tools/test_xmnpu_robustness.py:313-325`），并在每个子进程设 20s timeout（`_fuzz_case`，`:194`）。
- 断言 `rc∈{0,2}`、无 `Traceback (most recent call last)`、stdout 可解析、rc=2 时 `error.code` 为 `E_*` 且 diagnostics 非空、rc=0 时 `status=="analyze_only"`、无 null 可选字段。当前 15 例全部 rc=2，全部通过，没有观察到误报。
- 未发现“合法变异被误判”的情况：若未来某个变异仍是合法模型，rc=0 + `status=="analyze_only"` 是被接受的（与既有 `cli_analyze_only_exit0` 契约一致）；若它反而进入 lowering 并 rc=3，应视为 CLI 分析模式契约回归，测试报错是合理的。
- 覆盖限制（非本轮阻断）：
  1. 当前 15 个变异全是损坏的 protobuf，故 fuzz 的 rc=0/`analysis_status` 分支实际未被 fuzz 覆盖；rc=0 路径由另有的非 fuzz 用例覆盖。
  2. `_no_null_optional_fields`（`:168-181`）只检查顶层 `error` 与 `diagnostics` 列表，不递归检查 `lowering` 等嵌套报告；当前输出没有嵌套 null，但未来若在这些位置产生诊断，测试不会捕获。
  3. `no_traceback` 只匹配标准异常文本；没有要求 JSON 模式下 stderr 必须为空。当前 15 例 stderr 未见异常。
- 这些是“测试盲区/可补强”项，不改变当前 PASS 结论。

## 5. 发现与建议（均为非阻断）

### F1（低；既有遗留，建议后续补）`compile_report.json` / auto-split `segmentation.json` 仍静默吞 OSError

- 位置：`tools/xmnpu_compile.py:1124-1129`（out_dir `compile_report.json`）与 `:718-723`（auto-split `segmentation.json`）。
- 现象：当 `--out` 目录中的 `compile_report.json` 预先存在为目录时，CLI 仍 rc=0、stdout `status="ok"`、无 `error`，报告文件没有写出；`compile_report.json` 仍是目录。
- 复现（临时目录，不改仓库）：
  ```python
  # /tmp 下生成一个合法 Add ONNX，然后：
  # mkdir -p /tmp/r22_out; mkdir /tmp/r22_out/compile_report.json
  # tools/mlvenv/bin/python tools/xmnpu_compile.py /tmp/r22_add.onnx --precision f16 --out /tmp/r22_out --json
  ```
  实测 rc=0、`status=ok`、无 `E_REPORT`。`segmentation.json` 在触发自动分段时同理，代码路径已确认。
- 评估：不是本轮引入，也不是 `E_INTERNAL`；但若 P4 承诺“报告写入失败必须可见”，这两个路径仍有遗漏。建议在同一个 `except OSError` 中构造 `E_REPORT`（沿用报告错误策略）并加用例；至少应在文档中明确 out_dir 报告是 best-effort。**不阻断本轮 patch**。

### F2（低；兼容性声明）错误 JSON 形状由“nullable 键”改为“可选键”

- 位置：`tools/xmnpu_ir.py:247-256`、`:307-315`。
- 内部兼容已通过全部请求测试；未发现无条件索引可选键的消费者。外部消费方若严格依赖 `error.node/op/hint` 键始终存在，需同步。建议在发布说明/接口文档中明确该 schema 变化。**不阻断**。

### F3（文档/命名建议）`E_REPORT` 的文档与诊断注册

- 实现与本轮任务一致地使用 `E_REPORT`；旧笔记仍有 `E_INTERNAL`/`E_REPORT_IO` 的表述（见 §3.3）。
- `E_REPORT` 不在 `DIAGNOSTIC_CODES` 中，和 `E_INTERNAL` 的现状一致；目前不影响测试。若要形成稳定 CLI 错误码契约，建议在文档列出 CLI/报告层错误码，或决定是否纳入 IR 注册表。**不阻断**。

### F4（Nit）fuzz 测试小项

- `tools/test_xmnpu_robustness.py:312` 使用 `open(paths["valid_add"], "rb").read()` 未显式关闭；仅可能产生 ResourceWarning。
- `--report` 的文本（非 JSON）失败分支和“编译错误 + report 落盘失败”分支未在自动化 39 例中断言；我已在 §3.1 手工验证文本分支输出 `[E_REPORT]`。

## 6. 结论与窗口/后续

- **PASS**：3 个目标文件 + 补充的 compile 测试文件的改动与任务目标一致；请求的 4 组命令全部通过；错误 JSON 不再输出 null 可选字段；新增 fuzz/report 用例有效；无设备风险（本轮不触设备）。
- 建议后续（不阻断本 review）：修 F1 的静默 report 写入并补测试；同步 P4 笔记中的旧 23 例/E_INTERNAL/E_REPORT_IO 描述；为 JSON schema 变化加一句兼容性说明。
- 本 note 之外未改任何仓库文件；未运行 `adb`/`su`/设备/runner；未 commit。

## 7. 复核命令汇总

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python -m py_compile \
  tools/xmnpu_compile.py tools/xmnpu_ir.py \
  tools/test_xmnpu_robustness.py tools/test_xmnpu_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_compile.py       # 29/29
tools/mlvenv/bin/python tools/test_xmnpu_ir.py            # 34/34
tools/mlvenv/bin/python tools/test_xmnpu_robustness.py --no-write  # 39/39
```
