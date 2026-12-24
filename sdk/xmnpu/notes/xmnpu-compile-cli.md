# xmnpu_compile CLI / Python API（P0 / task-p0-cli）

日期：2026-12-21。文件：`tools/xmnpu_compile.py`、`tools/test_xmnpu_compile.py`。
规格见 `notes/xmnpu-v1-spec.md` §4。

## 1. 用法

```bash
tools/mlvenv/bin/python tools/xmnpu_compile.py model.onnx \
  [--shape NAME=DX...] [--default-batch N] [--default-dims SYM=INT] \
  [--precision auto|f32|f16|i8|u8] [--out DIR] [--analyze-only] \
  [--emit-ir] [--no-plan] [--strict-lowering] [--reference] [--no-fold] \
  [--json] [--report FILE]
```

- 默认流程：ONNX → IR v2（`xmnpu_onnx_importer.import_onnx`，含 shape 绑定/常量折叠/verify）
  → `lowerable_diagnostics` 检查 → 若全部可 lowering：`to_legacy_ir` → `xmnpu_graph_compiler.compile_graph`
  → 写 `OUT/ir_v2.json`、`OUT/plan.xkg`、`OUT/compile_report.json`。
- `--analyze-only`：只导入/校验/诊断并写 IR（不 lowering）；有未支持算子也退出 0。
- `--reference`：对成功 lowering 的图额外运行 `interpret`，在报告里记录输出 fnv64（CPU 参考，纯本地）。
- `--json`：stdout 输出完整 JSON 报告/错误对象；`--report FILE` 另存。
- 报告落盘：`--report FILE`、`--segment-report FILE`、`--out DIR` 的
  `compile_report.json` 与自动分段 `segmentation.json` 写失败均为 `E_REPORT`（退出 2；
  `--json` 时错误 JSON 到 stdout，文本模式 `[E_REPORT] ...` 到 stderr）；错误/诊断 JSON 的
  可选 `node`/`op`/`hint` 键在值为 `None` 时省略（2026-12-24 起）。例外：编译失败分支中
  `--report` 写入失败仍 best-effort，以主错误为准。
- 退出码：`0` 成功（含 analyze-only）；`2` 导入/IR/shape/属性/诊断错误（输出 `[E_*]` 或 JSON error/diagnostics）；
  `3` IR 合法但尚有算子无 P0 lowering（`status="lowering_unsupported"`，诊断 `E_LOWERING`，`--strict-lowering` 时改为 2）。
- 不预期异常有兜底 `E_INTERNAL`，不会裸 traceback 退出。

## 2. Python API

```python
import sys; sys.path.insert(0, "tools")
from xmnpu_compile import compile_model, CompileResult
res = compile_model("model.onnx", shape={"x": [1,3,224,224]}, precision="f16",
                    out_dir="build/foo", run_reference=False)
res.status      # "ok" | "lowering_unsupported" | "analyze_only"
res.report      # dict（graph 摘要、diagnostics、lowering、plan 大小/路径等）
res.graph       # xmnpu_ir.Graph（可 .save()/.to_json()）
res.diagnostics # List[xmnpu_ir.Diagnostic]
```

- 导入/校验/诊断错误抛 `xmnpu_ir.XmnpuError`（`.code/.diagnostics/.format()/.to_json()`）。
- `strict_lowering=False` 时非 lowering 图返回 `status="lowering_unsupported"` + diagnostics；
  `strict_lowering=True` 抛 `XmnpuError.from_diagnostics`（`E_LOWERING`）。
- P0 精度参数仅记录，不做 dtype 转换（`precision_note` 在报告里说明）。

## 3. P0 限制（如实记录）

1. 现有 legacy lowering（`xmnpu_onnx_min.py`）是 FSR4 专用前端：要求 f16 输入/权重；Conv 要求 C%16==0、
   stride1/dilation1/group1/方核；不支持 f32→f16 转换。因此本 CLI 当前仅对「f16 模型 + 现有 P0 lowering
   算子子集 + legacy 约束」能产出 plan；f32/真实 ONNX 模型会得到清晰的 `E_LOWERING` 诊断（退出码 2 或 3），
   待 P1 通用 lowering/算子/精度路线完成。
2. `--precision i8/u8` 仅被接受但不转换 dtype（P1 量化路线）。
3. 未接设备；plan 的设备执行/真机验证由后续 P1/P4 runner 负责。
4. 测试模型：f16 Conv(16→16,3x3,pad1)+Relu；覆盖动态 shape 绑定、IR 落盘/回读、plan 生成、未支持 op（MaxPool）
   诊断/退出码、analyze-only、缺少模型文件等 17 项断言。

## 4. 测试（真实运行）

```
$ tools/mlvenv/bin/python tools/test_xmnpu_compile.py
PASS dynamic_requires_binding / api_compile_ok / api_plan_written / api_ir_written /
     api_ref_outputs / ir_roundtrip_via_cli_file / cli_success_exit0 / cli_success_json_status /
     cli_success_plan_file / cli_success_report_file / cli_unsupported_exit3 / cli_unsupported_diag /
     cli_strict_exit2 / cli_analyze_only_exit0 / cli_dynamic_exit2 / cli_dynamic_code / cli_missing_exit2
SUMMARY 17 passed, 0 failed
```

## 5. 后续（P1 接入点）

- 替换/扩展 `to_legacy_ir` 为通用 lowering（IR v2 → xmnpu_graph_compiler）；CLI 只依赖
  `compile_model(..., lowering=...)` 可插拔后端。
- 支持 f32 模型：权重/激活 f16 舍入或 f32 内核路线；`--precision` 生效并写入编译计划元数据。
- 与 `xmnpu_model_lib.py` 打通：`prepare` 后的 ONNX → CLI 编译 → runner 真机 → `compare_outputs` 报告。
