# P4 CI：自包含主机回归 10→17 项与陈旧 ops 测试修复（Round 40）

> 2026-12-25 06:25（Asia/Shanghai）· lead · **仅 CI 配置、测试与文档；不改编译语义、lowering、passes、guard/preflight
> 规则或 waiver；未触设备/ADB；无新 ELF/plan。**

## 1. 变更

### `.github/workflows/xmnpu-local-ci.yml`

`host-local` → `Self-contained compiler regressions (no device, no artifacts)` 步骤在原有 10 项之后新增：
`test_xmnpu_layout_ops.py`、`test_xmnpu_convtranspose.py`、`test_xmnpu_pool.py`、`test_xmnpu_bcast.py`、
`test_xmnpu_ops_kernels.py`、`test_xmnpu_tileir_loop.py`、`test_xmnpu_p2_tmaloop.py`。
自包含主机回归现为 **17 项**（原来 10 项：robustness、conv_guard、e2e_registry、IR、passes `--self-contained`、
ONNX conv/gather/gather_k64/slice/groupconv）。其余条件步骤与 device job 未改，工作流仍未在 GitHub 远端触发。

### `tools/test_xmnpu_ops_kernels.py`

- 文档字符串 `reduce_f16` 的 mode 列表补 `prod`（Round 34 已支持 ReduceProd）。
- 删除 `test_rejections` 中过期的 `mode="prod"` 拒绝用例；该用例在 Round 34 后仍期望 `mode must be`，
  导致整份测试在干净归档与工作区都失败。其余拒绝用例保留。
- 修复后 `tools/test_xmnpu_ops_kernels.py`：`xmnpu_ops tests: 8/8 operator groups PASS`，
  `rejection diagnostics: OK (21 cases)`（由 22→21，仅删除过期 prod 项）。

## 2. 干净归档验证（无 artifacts/prepared/golden）

按 CI 相同方式用 `git archive HEAD`（2039c6f）建干净归档 `/tmp/xmnpu_clean_ci_r40`，仅覆盖本轮两个
工作树文件后，逐条执行 self-contained 17 个命令：

- **17/17 命令 rc=0**（日志 `/tmp/round40_clean_ci.log`；`passes --self-contained` 因首次 shell 引号误用后单独复跑，
  输出 `23/23 passed in 0.02s, 0 failed`）。
- 新增 7 项结果：
  - `test_xmnpu_layout_ops.py`：`LOCAL RESULT 30/30`（1 s）
  - `test_xmnpu_convtranspose.py`：`22 passed, 0 failed`（1 s）
  - `test_xmnpu_pool.py`：`LOCAL PASS (13 cases)`（1 s）
  - `test_xmnpu_bcast.py`：`LOCAL PASS (16 cases)`（1 s）
  - `test_xmnpu_ops_kernels.py`：修后 `8/8 operator groups PASS`、`21 cases`（1 s）
  - `test_xmnpu_tileir_loop.py`：`15/15 PASS`（1 s）
  - `test_xmnpu_p2_tmaloop.py`：`passed=237 failed=0`、`OK`（1 s）
- PyYAML 解析通过：`YAML_OK jobs=host-local,device-smoke`。
- 候选筛选：在干净归档中额外试跑的部分文件被排除，原因包括依赖
  `artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf`（`test_xmnpu_tileir.py`、`test_xmnpu_reduce_anyd.py`）、
  `tools/npu/out` 或模型资产（`test_xmnpu_memplan.py`、`test_xmnpu_onnx_int8.py`）、比较旧断言失败
  （`test_xmnpu_tileir_ops.py`、`test_xmnpu_codegen_patterns.py`）等；未纳入本轮。
- 说明：既有 `test_xmnpu_onnx_conv.py` 在无 runner/artifacts 的干净归档里仍打印预存的 ADB FAIL 提示但 rc=0，
  属原有行为，非本轮新增测试所致。

## 3. 工作区回归（`/tmp/round40_regress.log`，EXIT=0）

本轮只有测试与 CI YAML 改动，仍完整复跑主机矩阵：IR 35/35（6.00 s）、lowering **248/248**、
passes 29/29（25.51 s）、compile 32/32、guard 209/209（ran=209 failures=0 errors=0 skipped=0）、
preflight 65/65、robustness 40/40（`--no-write`）、QA 26/26（36.9 s）。
`models/reports/p4_robustness.json` 未写脏；工作树仅本轮文件。

## 4. 复核与限制

- 独立只读复核：free-beam（Timeline `p4-ci-expand-review`）**PASS**，仓库未修改；报告
  `/tmp/free_eval/beam_r40/review.md`，日志 `/tmp/free_eval/beam_r40/logs/`。其独立在
  `git archive HEAD` + 覆盖两处改动的干净归档中验证：无 artifacts、`models/golden` 仅 `.gitkeep`；
  PyYAML 解析 workflow OK、self-contained 命令数 17；**17/17 命令 rc=0**；
  `test_xmnpu_ops_kernels` 8/8 PASS、21 rejection diagnostics，prod 修复与 `xmnpu_ops`/GC 行为一致
  （低优先级覆盖缺口：`test_reduce` 未直接覆盖 prod 数值）；`test_xmnpu_p2_tmaloop` passed=237 failed=0，
  guard subprocess 路径自包含且通过；依赖/资产审计确认 17 条均不依赖 g++/adb/device/NDK 或 gitignored assets。
  残余风险：后续模型库/e2e/QA 步骤仍依赖未入库资产；device smoke 未验证；clean run 使用仓库 venv
  而非全新 Ubuntu Python。未使用 iceman（按用户口径）。
- 本轮新增测试均为主机/离线、无设备访问；不新增 ELF、plan、guard 规则/waiver，不改编译器语义。
- 远端 GitHub Actions 仍未触发（本地无授权/网络条件）；workflow 仅在本地干净归档验证；
  device-smoke job 仍需 self-hosted runner/NDK/adb，未运行。
- 未穷举仓库全部 `test_xmnpu_*.py`；本轮只扩展自包含步骤，依赖未入库资产的条件步骤保持不变。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
# 本地全量矩阵
tools/mlvenv/bin/python tools/test_xmnpu_ops_kernels.py
# 干净归档 17 项（在无 artifacts/models/prepared 的 checkout 中，含本轮两个改动文件）
# 按 .github/workflows/xmnpu-local-ci.yml 的 Self-contained step 逐条执行
```

## 6. 变更文件

- `.github/workflows/xmnpu-local-ci.yml`（根仓库；不进入 sdk/xmnpu）
- `tools/test_xmnpu_ops_kernels.py`（同步入 sdk）
- `notes/xmnpu-p4-ci-expand.md`（新增）
- `notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-ci-passes-selfcontained.md`（同步更新/后续注）
