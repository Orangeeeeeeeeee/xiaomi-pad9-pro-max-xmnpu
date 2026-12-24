# P4 CI：passes 自包含测试子集接入 host-local（Round 31）

> 2026-12-25 02:45（Asia/Shanghai）· lead · **仅 CI/测试基建与文档，不改编译器、lowering、passes 语义、
> guard/preflight 规则或 waiver；未触设备/ADB；无新 ELF/plan。**
>
> **后续（2026-12-25 06:25，Round 40）**：自包含步骤已由 10 项扩至 **17 项**（新增 layout_ops、convtranspose、
> pool、bcast、ops_kernels、tileir_loop、p2_tmaloop；并修复 ops_kernels 过期 prod 拒绝用例），详见
> `notes/xmnpu-p4-ci-expand.md`。本文保留 Round 31 时点记录。

## 1. 变更

### `tools/test_xmnpu_passes.py`

- 新增 `MODEL_DEPENDENT_TESTS = frozenset({...})`（6 个），明确列出依赖
  `models/prepared`、`models/onnx` 或 `compile_model` 的 artifacts 的用例：
  - `test_verify_shapes_prepared_models`（遍历 `models/prepared`）
  - `test_conv_affine_densenet_local`（`densenet121`）
  - `test_optimize_pipeline_and_optin`（`mnist`）
  - `test_compile_default_sha_and_optin`（`mnist`/`super_resolution`）
  - `test_e2e_local_models_bitwise`（存在资产时运行）
  - `test_cli_passes_json_and_errors`（`super_resolution`）
- `main()` 新增 `--self-contained`：
  - 过滤在 `--list` 与 `--only` 之前应用，因此 `--list --self-contained` 也只列出纯图优化
    用例（29→**23**）；
  - `--only` 过滤后若为空仍保持原报错并返回 2；新增最终空集合防御（`no tests selected`，返回 2）。
- 默认（不带 `--self-contained`）行为不变：仍运行全部 **29** 个用例。

### `.github/workflows/xmnpu-local-ci.yml`

- `host-local` → `Self-contained compiler regressions (no device, no artifacts)` 步骤在
  `test_xmnpu_ir.py` 之后增加：
  `python tools/test_xmnpu_passes.py --self-contained`。
- 该步骤现为 **10 项**：robustness、conv_guard、e2e_registry、IR、passes 自包含、ONNX
  conv/gather/gather_k64/slice/groupconv。其余条件步骤未改；工作流未在 GitHub 远端触发。

## 2. 验证

### 2.1 工作区（有完整模型资产）

```bash
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_passes.py --list
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_passes.py --list --self-contained
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_passes.py --self-contained
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_passes.py
```

结果：

- `--list`：29；`--list --self-contained`：**23**；差集恰为上面 6 个模型/artifacts 相关测试。
- `--self-contained`：**23/23 passed in 0.02s, 0 failed**。
- 全量：**29/29 passed in 23.85s, 0 failed**。
- PyYAML `safe_load`：通过，jobs 为 `device-smoke`、`host-local`。

### 2.2 无 `models/`、无 `artifacts/` 的干净归档

当前改动未提交，因此用 HEAD `69ccece` 的 `git archive` 生成干净树，并把两个修改文件覆盖进去：

```bash
CLEAN=/tmp/xmnpu_clean_ci_passes
rm -rf "$CLEAN"; mkdir -p "$CLEAN"
git archive HEAD | tar -x -C "$CLEAN"
cp tools/test_xmnpu_passes.py "$CLEAN/tools/test_xmnpu_passes.py"
cp .github/workflows/xmnpu-local-ci.yml "$CLEAN/.github/workflows/xmnpu-local-ci.yml"
test ! -e "$CLEAN/models/prepared"; test ! -e "$CLEAN/artifacts/mac-analysis"
```

在 `$CLEAN` 中使用 `PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python` 逐条运行 10 个
self-contained 命令，全部返回 0（日志 `/tmp/xmnpu_clean_ci_passes.log`，仅临时证据）：

| 步骤 | 结果 |
|---|---|
| robustness | 40/40 PASS |
| conv_guard | 11/11 |
| e2e_registry | 3/3 |
| IR | 35/35（4.41 s） |
| passes `--self-contained` | 23/23（0.02 s） |
| ONNX conv | 9/9 |
| ONNX gather | 12/12 |
| ONNX gather_k64 | 13/13 + diagnostic |
| ONNX slice | 8/8 |
| ONNX groupconv | 8/8 |

干净树中 `models/prepared`、`artifacts/mac-analysis` 均不存在；未安装任何资产、未写仓库跟踪文件。

## 3. 文档与 SDK 同步

- 新增本笔记与 `notes/xmnpu-p4-sdk-sync-20261225-ci-passes.md`。
- 更新：`notes/xmnpu-toolchain-status.md` §85、`notes/xmnpu-v1-acceptance.md`、
  `README.md`（CI 9→10 项与 SDK 计数）、`sdk/xmnpu/tools/test_xmnpu_passes.py`、
  `sdk/xmnpu/notes/...`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md`。
- `.github/workflows/xmnpu-local-ci.yml` 仅保留在根仓库（按既有约定不同步 SDK）。

## 4. 限制与复现

- 6 个依赖未入库模型/artifacts 的用例仍不在自包含 CI 中；完整 passes 29/29 需本地资产。
- GitHub 远端 workflow 未触发；干净归档使用 `tools/mlvenv/bin/python` 执行，CI runner 的 `python`
  环境未在本机实测，但 workflow 既有依赖安装步骤不变。
- 没有运行/修改任何设备、ELF、plan、guard/preflight 规则；不改变默认全量测试行为。
- 复现：先执行 2.1，再按 2.2 在两处修改文件覆盖后逐条运行 10 个命令；如需重新验证 PyYAML，可执行
  `tools/mlvenv/bin/python -c "import yaml; yaml.safe_load(open('.github/workflows/xmnpu-local-ci.yml'))"`。
