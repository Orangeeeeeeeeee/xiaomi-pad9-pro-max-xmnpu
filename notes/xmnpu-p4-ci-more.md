# P4 CI：自包含主机回归 17→21 项（Round 48）

> 日期：2026-12-25 09:35（Asia/Shanghai）· 实现：lead · 只读复核：free-beam（**PASS**）
> 触发：goal 续作的 P4 模型覆盖/CI/文档/提交项；选择 4 个在干净归档已确认自包含的主机测试扩入
> `.github/workflows/xmnpu-local-ci.yml` 的 self-contained 步骤（17→21）。
> **范围：仅 CI YAML/文档；未改编译器/lowering/passes/内核/guard/preflight，未触设备/ADB/NPU、无新 ELF/plan。**

## 1. 结论

- self-contained 主机回归步骤由 **17 项扩为 21 项**，新增：
  - `tools/test_xmnpu_phase.py`（37/37）
  - `tools/test_xmnpu_kgraph_runner_cli.py`（19/19）
  - `tools/test_xmnpu_p3_queue.py`（OK，19 tests；offline/no device）
  - `tools/test_xmnpu_p4_queue.py`（OK，13 tests；offline/no device）
- 仅修改 `.github/workflows/xmnpu-local-ci.yml`（新增 4 行命令）；其余保持原样。
- PyYAML 解析正确，`host-local` self-contained 步骤的命令计数为 **21**；`git archive HEAD` +
  覆盖 workflow 的干净归档（无 artifacts/prepared/golden）21/21 命令 `rc=0`。
- 主仓全量主机回归 `OVERALL_RC=0`（详见 §4）。

## 2. 背景

- 当前 HEAD 为 `da5cea2`（Round 47 P2 LeakyRelu 布局通用化与同步）；此前干净归档探测
  （Round 48 开始）已确认 `phase`、`kgraph_runner_cli`、`p3_queue`、`p4_queue` 在无资产的树中通过；
  其余候选（`test_xmnpu_model_lib.py`、`fp8_decode`、`int8_qdq`、guard v5 registry 等）因依赖
  `models/golden/` 或 artifacts 未纳入。
- 本轮属 P4 CI 与提交项，直接对应 `notes/xmnpu-p4-noncnn.md`、`README.md` 的 CI 现状；不改任何
  编译器行为，属低风险增量。

## 3. 改动

### 3.1 CI workflow

文件 `.github/workflows/xmnpu-local-ci.yml` 的 `Self-contained compiler regressions (no device, no artifacts)`
步骤在末尾追加：

```yaml
          python tools/test_xmnpu_phase.py
          python tools/test_xmnpu_kgraph_runner_cli.py
          python tools/test_xmnpu_p3_queue.py
          python tools/test_xmnpu_p4_queue.py
```

> 工作流文件仅根仓库维护，按既有规则不进入 `sdk/xmnpu/`。

### 3.2 基线测试选择

在 `git archive HEAD` + 覆盖 workflow 的无资产归档中先探测候选：

| 测试 | 结果 |
|---|---|
| `test_xmnpu_phase.py` | 37/37 PASS |
| `test_xmnpu_kgraph_runner_cli.py` | 19/19 PASS |
| `test_xmnpu_p3_queue.py` | OK |
| `test_xmnpu_p4_queue.py` | OK |
| `test_xmnpu_model_lib.py` | FAIL：缺 `models/golden/` |
| `test_xmnpu_fp8_decode.py` | FAIL：4 errors（缺资产） |
| `test_xmnpu_int8_qdq.py` | FAIL：缺 golden/资产 |
| `test_xmnpu_guard_gemm_v5_registry.py` / `test_xmnpu_guard_v5safe_registry.py` | FAIL：依赖 artifacts |

## 4. 验证证据

- **YAML**：`yaml.safe_load` 通过；jobs `host-local,device-smoke`；self-contained 命令数 21。
- **干净归档**（`/tmp/round46_clean_ci.log`，job `bash-5602ffcf4b344c8c`，`OVERALL_RC=0`）：
  21/21 命令 rc=0；新增 4 项输出：phase `RESULT 37/37`、kgraph_runner_cli `19/19 PASS`、
  p3_queue `OK`、p4_queue `OK`。
- **主仓全量回归**（`/tmp/round46_regress.log`，job `bash-1665d58a13db4b0a`，`OVERALL_RC=0`）：
  - `test_xmnpu_ir.py` 35/35（5.93s）
  - `test_xmnpu_lowering.py` 275/275
  - `test_xmnpu_passes.py` 29/29（23.96s）
  - `test_xmnpu_compile.py` 32/32
  - `test_xmnpu_guard.py` 209 tests OK
  - `test_xmnpu_preflight.py` 65 tests OK
  - `test_xmnpu_robustness.py --no-write` 40/40 PASS
  - `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（34.5s）
- **设备**：未触 ADB、未触 NPU/设备；无新 ELF（guard 日志显示已审内核清单不变）。

## 5. 只读复核

- free-beam（Timeline `p4-ci-more-review`）**PASS**（报告 `/tmp/free_eval/beam_r46/review.md`，
  未修改仓库、未触设备/ADB/NPU）：
  - 审计 HEAD `da5cea2bc7241ee0a25d116c2d498de39e282c03`，工作树仅 `.github/workflows/xmnpu-local-ci.yml` 修改；
  - 干净归档（`git archive HEAD` + 覆盖 workflow）无 artifacts/prepared/golden；PyYAML OK
    （jobs=host-local,device-smoke；self_contained_commands=21）；21/21 命令 rc=0；
  - 新增 4 项结果：phase 37/37、kgraph_runner_cli 19/19、p3_queue OK（19 tests）、p4_queue OK（13 tests）；
  - 依赖审计：phase 默认 local selftest（仅 `--verify` 用 adb/runner，workflow 未启用）；kgraph_runner_cli
    编译主机侧 C++ CLI（不访问设备/ADB/NDK）；p3/p4 queue 明确 offline；未新增设备依赖；
  - 文档一致性：workflow/主笔记/toolchain §102/README 与实现一致；
  - 残余风险（非阻断）：未触发远端 GitHub Actions；21 项仍非全部测试；clean run 使用仓库 venv 而非
    全新 Ubuntu runner；phase 含设备模式代码但默认不启用；无新编译器/内核/ELF/真机证据。

## 6. 限制

- 仅本地 CI 配置/文档，不等同于 GitHub Actions 远端执行；`device-smoke`/NDK/adb 未跑。
- 21 项仍只是全部 `tools/test_xmnpu_*.py` 的自包含子集；许多测试依赖未入库 artifacts/模型资产。
- 未新增编译器/内核功能，不改 guard/preflight/waiver/内核字典；无新真机证据。
- 干净归档使用仓库 venv 的 Python 解释器（含依赖），而非全新 Ubuntu runner 环境。
- `test_xmnpu_kgraph_runner_cli.py` 运行时会调用 `g++` 编译主机侧 C++ CLI（GitHub ubuntu runner 带 g++，
  本地验证环境也有；未在 workflow 显式安装/测试该依赖）。
- 未使用 iceman 免费模型（按用户口径）；复核使用 free-beam。

## 7. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
# 完整全量主机回归见 /tmp/round46_regress.log 命令序列（IR/lowering/passes/compile/guard/preflight/robustness/QA）
# 干净归档验证（示例）
tmp=$(mktemp -d /tmp/xmnpu_clean_ci_r46.XXXXXX)
git archive HEAD | tar -x -C "$tmp"
cp .github/workflows/xmnpu-local-ci.yml "$tmp/.github/workflows/"
# 在 $tmp 中按 YAML self-contained 步骤逐条执行（21 条）
python - <<'PY'
import yaml
w = yaml.safe_load(open('.github/workflows/xmnpu-local-ci.yml'))
step = [s for s in w['jobs']['host-local']['steps'] if s.get('name','').startswith('Self-contained')][0]
print('\n'.join(l.strip() for l in step['run'].splitlines() if l.strip().startswith('python tools/')))
PY
```
