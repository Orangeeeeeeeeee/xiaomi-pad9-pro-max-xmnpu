# P4 失败路径/健壮性诊断矩阵

> 更新时间：2026-12-22（kc-model，task-82）。`tools/test_xmnpu_robustness.py` 真实
> subprocess 执行 **23 个负例**，结果 `models/reports/p4_robustness.json`
> （`ok=true`, `cases_passed=23/23`）。所有用例断言：非零预期 rc、无 traceback、
> 明确 `E_*` 错误码（有 JSON 时解析 `error.code`）、不触设备。

## 1. 23 用例矩阵

| 类别 | 用例（数量） | 期望/实际 rc | 实际诊断/行为（均无 traceback） |
|---|---|---:|---|
| 模型解析 | missing file、corrupt ONNX、empty ONNX（3） | 2 / 2 | `E_MODEL_PARSE`（JSON error.code） |
| opset / 动态形状 | opset 9、动态 batch 模型（2） | 2 / 2 | `E_UNSUPPORTED_OPSET`（提示 13–17）/`E_DYNAMIC_SHAPE`（要求静态 shape） |
| 不支持的算子 / P1 缺口 | FakeOp、Sin（P1 不支持）（2） | 2/2、3/3 | FakeOp=`E_UNSUPPORTED_OP`（JSON）；Sin 走 P1 lowering `rc=3`（诊断 JSON） |
| 前端校验 | Conv bad shape、undefined tensor（ghost）、坏 shape/未知 shape key/重复 shape、default dims（6） | 2 / 2 | Conv=`E_SHAPE_INFER`；ghost=`E_SSA`；其余 shape 系列诊断报文含 `[E_SHAPE_INFER]` |
| CLI 参数 | 未知 `--out-dir`、未知 `--local-only`、非法 `--precision`（3） | 2 / 2 | argparse 用法/错误（`rc=2`，无 traceback）；无 `--out-dir`/`--local-only` 选项 |
| 精度/路径组合 | P1 + f32、`--bundle-only` 缺 dir、tileir + p0（3） | 2 / 2 | `E_DTYPE`/`[E_BUNDLE]`/`E_LOWERING`（结构化诊断） |
| 报告/设备前安全 | `--report-dir` 是目录、P1 preflight 坏 plan、P1 guard 坏 plan、P1 guard 坏 ELF（4） | 2 /1 /1 /1 | report 路径现报 `[E_INTERNAL] cannot write report ... Is a directory`（见 §3-4 缺口）；preflight/guard 输出 JSON `ok=false`、`errors=1`、`rc=1`；均未调用 adb |

完整逐案 argv、rc、stdout/stderr head 与 JSON code 见 `models/reports/p4_robustness.json`；
测试内置只使用临时目录和合成 ONNX/plan/ELF，**无 adb/subprocess 设备命令**。

## 2. 已覆盖的错误码

`E_MODEL_PARSE`、`E_UNSUPPORTED_OPSET`、`E_DYNAMIC_SHAPE`、`E_UNSUPPORTED_OP`、
`E_SHAPE_INFER`、`E_SSA`、`E_DTYPE`、`E_BUNDLE`、`E_LOWERING`、`E_INTERNAL`；
preflight/guard 坏 plan/ELF 以 JSON `ok=false` + rc=1 报告。CLI/编译错误均清晰诊断，
无 Python traceback。

## 3. 仍存在的缺口（如实记录）

1. **编译期异常边界**：除测试中的 23 类，任意内部 bug（如除零、None 解引用）仍可能
   走到 `E_INTERNAL` 或顶层捕获；没有对未知异常的通用 fuzz/ONNX mutator 覆盖。
2. **P2 tileir/gen 缺文件**：未知 kernel、tile recipe/ELF 不匹配、sob 偏移越界等仅靠
   preflight/guard 单测覆盖，未做随机 plan/ELF 变异；当前 23 用例为定向代表。
3. **运行期诊断**：真机 `StreamSync=10/14`、`rc=8/139` 等由 E2E/guard 报告呈现；
   本脚本不触设备，未覆盖运行期故障注入（如超时/段错误）的自动化回归。
4. **报告错误码未分类**：`--report-dir` 是目录实际回 `E_INTERNAL`（而非专用 IO/报告错误码，
   依赖顶层捕获且无 traceback）；错误 JSON 的 `hint/node/op` 在部分路径为 null。后续可
   在 CLI 落盘处显式捕获 OSError 并归类 `E_REPORT_IO`（本轮不改生产代码）。
5. **非 v1 算子**：Loop/NonMaxSuppression/QLinear 等仍以“明确不支持”诊断，不是 v1
   目标；int8 QLinearConv 在 P1 二期，未在本矩阵做数值正确性回归（golden 侧另见
   task-80 `notes/xmnpu-model-library.md` §7）。**int8 两模型目前仍 blocked / local fail**
   （e2e run_case/IO precision 与 compile f32/int8 lower 由 kc-ir task-83 最小补丁支持），
   本轮不标 PASS、不做设备。

## 4. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_robustness.py     # 23/23 PASS，无设备
tools/mlvenv/bin/python tools/xmnpu_compile.py --help      # CLI 诊断入口
```
