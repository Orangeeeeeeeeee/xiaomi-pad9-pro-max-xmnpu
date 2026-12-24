# xmnpu Round 31 P4 CI passes 自包含子集 SDK 同步（2026-12-25 02:45）

## 1. 范围与结论

- Round 31（lead）：**P4 CI 主机自包含回归扩项（仅 CI/测试/文档，无设备、无新 ELF/plan）**。
  - `tools/test_xmnpu_passes.py` 增加 `--self-contained` 与 `MODEL_DEPENDENT_TESTS`
    （6 项依赖 `models/prepared` / `models/onnx` / `compile_model` 的测试）；过滤位于
    `--list`、`--only` 之前，默认全量仍为 29/29；自包含子集 **23/23**。
  - `.github/workflows/xmnpu-local-ci.yml` 的 host-local “Self-contained compiler
    regressions” 步骤在 IR 后加入 `python tools/test_xmnpu_passes.py --self-contained`，
    9 项变 **10 项**；workflow 仅根仓库，不同步到 SDK。
  - `git archive 69ccece` 干净树（无 `models/prepared`、`artifacts/mac-analysis`）覆盖
    两个修改文件后，10 条自包含命令全部 rc=0；完整过程见
    `notes/xmnpu-p4-ci-passes-selfcontained.md`。
  - **未触设备/ADB、未做真机验证、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。

## 2. 同步文件（root → `sdk/xmnpu/`，逐字节一致）

| 文件 | 大小 (B) | sha256 | 状态 |
|---|---:|---|---|
| `tools/test_xmnpu_passes.py` | 70,745 | `5b8b5e68ede5cead4f7cbdeab5dad4c45072e82401cb4c0cedc3c23e8d5f4f0c` | 更新（+19 行；`--self-contained`/过滤） |
| `notes/xmnpu-p4-ci-passes-selfcontained.md` | 4,783 | `0471e3df25517c11a8a221ebc2263a4ed4ee8512070e31b26c5ba6db26d65b91` | 新增（任务笔记） |
| `notes/xmnpu-toolchain-status.md` | 188,315 | `79c1d787587104cdd6a31a068345ab0c30c344e10947a3f103dbb23e2854ea5b` | 更新（§85，02:45） |
| `notes/xmnpu-v1-acceptance.md` | 86,996 | `30479fbbb7159da4f30ade5b207caace557a1b43ee61a826e1e9ac37a7601b1c` | 更新（CI 自包含 9→10 项、passes 29/29） |

- 工具文件数不变（1 个更新）；新增 notes 2 篇（任务笔记 + 本文同步记录），同步更新 2 篇 notes。
  `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与 `sdk/README.md` 同步更新；
  根 `README.md` 的 CI 行与 SDK 行更新。自动同步范围 root/SDK 共享文件 SHA-256 一致。

## 3. 验证证据（全部主机/离线）

- `PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_passes.py --self-contained`
  → **23 passed, 0 failed**（0.02 s）；`--list --self-contained` 23 项；默认全量
  `test_xmnpu_passes.py` → **29/29 passed**（23.85 s）。
- YAML 解析通过：jobs `device-smoke`、`host-local`。
- HEAD `69ccece` 干净归档 `/tmp/xmnpu_clean_ci_passes`（无 models/prepared、无
  artifacts/mac-analysis）覆盖两修改文件后逐条运行 workflow 的 10 条自包含命令，全部
  `EXIT=0`：robustness 40/40、conv_guard 11/11、e2e_registry 3/3、IR 35/35、
  passes 23/23、ONNX conv 9/9、gather 12/12、gather_k64 13/13+诊断、slice 8/8、
  groupconv 8/8；完整日志 `/tmp/xmnpu_clean_ci_passes.log`。
- 本轮未重新跑依赖 artifacts/models 的主机回归；最近一次全量绿为 Round 30
  （IR 35/35、lowering 148/148、passes 29/29、compile 30/30、guard 209/209、
  preflight 65/65、robustness 40/40、QA 26/26）。**无真机验证**。
- 既有冻结件与 loop8/S1f/S1e/AB2b、Gate M2/M3 口径不变。

## 4. SDK 文档与计数

- 同步并写入本文后，`sdk/xmnpu` 元数据：`tools/` 顶层 `.py` **247** 个；
  `notes/` 顶层 `.md` **264** 篇（notes/ 共 267 文件）；`sdk/xmnpu` 总文件
  **1,388**（旧 1,386 + 新增 2 篇 notes）；总字节 **296532307 B**
  （全部常规文件字节求和，与上一轮同口径，包含既有 ignored artifacts/out 目录；
  root/SDK 自动同步 5 个共享文件（含本文）逐文件 SHA-256 一致）。
- 本轮新增/修改的 notes 为 `xmnpu-p4-ci-passes-selfcontained.md`、
  `xmnpu-toolchain-status.md`、`xmnpu-v1-acceptance.md`、
  `xmnpu-p4-sdk-sync-20261225-ci-passes.md`。
- 计数不含根 `README.md`（仅同步更新其 CI/SDK 行）与 `sdk/README.md`（在
  `sdk/xmnpu` 之外）。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_passes.py --self-contained
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_passes.py
# 干净归档验证（约 1 分钟）
rm -rf /tmp/xmnpu_clean_ci_passes && mkdir -p /tmp/xmnpu_clean_ci_passes
git archive 69ccece | tar -x -C /tmp/xmnpu_clean_ci_passes
cp tools/test_xmnpu_passes.py /tmp/xmnpu_clean_ci_passes/tools/
cp .github/workflows/xmnpu-local-ci.yml /tmp/xmnpu_clean_ci_passes/.github/workflows/
cd /tmp/xmnpu_clean_ci_passes
python tools/test_xmnpu_robustness.py
python tools/test_xmnpu_conv_guard.py
python tools/test_xmnpu_e2e_registry.py
python tools/test_xmnpu_ir.py
python tools/test_xmnpu_passes.py --self-contained
python tools/test_xmnpu_onnx_conv.py
python tools/test_xmnpu_onnx_gather.py
python tools/test_xmnpu_onnx_gather_k64.py
python tools/test_xmnpu_onnx_slice.py
python tools/test_xmnpu_onnx_groupconv.py
```

## 6. 未决/后续

- 自包含子集之外仍有 6 个 passes 测试依赖基线模型/artifacts，继续由 CI 的条件步骤
  （`models/prepared`、`artifacts/mac-analysis` 存在时）或本地全量回归覆盖。
- workflow 为本地/手动触发骨架，本轮未触发 GitHub 远端；签入后需在具备资产的
  runner 上补跑条件步骤。
- 后续继续总计划：P1 int8/算子覆盖、P2 计数循环/TMA/生成内核、P3 runner/融合/内存、
  P4 覆盖与文档；设备工作仍按持锁单窗口与失败冻结红线推进。
