# M8N guard/QA 硬化（M1 收尾）

- 日期：2026-12-29；分支 `ice/m8n-m1-qa`；基线 `6a118e5`（main）。范围：M8N 生产化 M1 剩余（guard 合同/文案 + QA 入册），不触设备、不 push、不 ff main。
- 计划依据：`fc4c8dd:notes/xmnpu-p2-m8n-production-plan.md`（M1）。main 已有 M8N/W2/W3/W4a 合同与测试文件，本次只做剩余硬化。

## 改动

- `tools/xmnpu_guard.py`（仅说明性文本）：更新 AB2b 探针 reviewed-P1 registry 文案的过时 `device NOT RUN`。
  - B8：`device PASS 20261228_225426`（`notes/xmnpu-p2-ab2b-b8-implementation.md`）。
  - M8N：`device PASS 20261229_004200`（`notes/xmnpu-p2-ab2b-m8n.md`）。
  - W2/W3/W4a 共享 ELF（`1b34824c…`）：W2 `FAIL 20261229_011000`（row-shift）；W3 `PASS 20261229_020500`（H1 both_shift_plus1）；W4a `PASS 20261229_031000`（dispatch=8）。同一 ELF，合同名/SHA/waiver 结构/`--no-waiver` 行为均不变。
- `tools/xmnpu_guard.py` p3[1] 结构校验：**无新增代码分支**（已有等价校验）。AB2b 探针 plan checker 已用精确 P3 列表等值固定 box rows：
  - M8N：A/C `P3==[512,1,1,1]`（p3[1]=1），B `P3==[512,8,1,1]`（p3[1]=8）；另有 A/C p2 rows=8、B box bytes/window/launch/layout 全量等值检查。
  - W2/W3/W4a：A/C p3[1]=1、B p3[1]=8（同上精确 P3 等值）；W3 复用 W2 checker 并映射为 `PLAN_AB2B_W3_*` 非豁免码。
  - B8：A/C p3[1]=1、B p3[1]=8。Probe-A：A/C p3[1]=1、B p3[1]=2。AB2a：A/C/B p3[1]=1。
  因精确列表已覆盖 p3[1]，未重复加第二套检查（避免冲突/重复报错码）；缺口为 0。
- `tools/test_xmnpu_p2_tma_probe_m8n.py`：补 2 条负例（`tma_a_p3_box_rows`、`tma_c_p3_box_rows`），验证 A/C P3 box rows（p3[1]）被篡改时被 `PLAN_AB2B_M8N_TMA` 拒绝；原有 B p3[1] 负例与正常合同 PASS 保持。
- `artifacts/xmnpu/qa/run_local_tests.py`（仓库忽略路径，未入 git）：加入 4 个离线 probe 合同测试，QA 26→30：
  - `p2_tma_probe_m8n`：`tools/test_xmnpu_p2_tma_probe_m8n.py`（离线/主机，M8N 8-node probe 合同）
  - `p2_tma_probe_w2`：`tools/test_xmnpu_p2_tma_probe_w2.py`（离线/主机，W2 dispatch=2 probe 合同）
  - `p2_tma_probe_w3`：`tools/test_xmnpu_p2_tma_probe_w3.py`（离线/主机，W3 sentinel probe 合同）
  - `p2_tma_probe_w4a`：`tools/test_xmnpu_p2_tma_probe_w4a.py`（离线/主机，W4a dispatch=8 probe 合同）
  4 项均为主机纯 Python/ELF 合同检查，不依赖设备、不依赖额外 ELF/夹具；超时 300s（实测远低于此）。

## 回归（主机/离线）

- `tools/test_xmnpu_guard.py`：**214/214 PASS**（worktree 缺失 gitignored `artifacts/` 基线夹具，使用临时只读 symlink 到主仓 `artifacts/`；结束后删除 symlink，worktree clean）。
- `tools/test_xmnpu_p2_tma_probe_m8n.py`：**16/16 PASS**。
- `tools/test_xmnpu_p2_tma_probe_w2.py`：**18/18 PASS**。
- `tools/test_xmnpu_p2_tma_probe_w3.py`：**30/30 PASS**。
- `tools/test_xmnpu_p2_tma_probe_w4a.py`：**46/46 PASS**。
- `tools/test_xmnpu_p2_gemm_ab2.py`：**269/269 PASS**（同上，临时只读 symlink `artifacts/xmnpu/p2gemm_static/ab2`）。
- `tools/test_xmnpu_p2_tma_probe_ab2b.py`：**17/17 PASS**（顺带确认 B8 合同未回归）。
- `artifacts/xmnpu/qa/run_local_tests.py`：**30/30 PASS**，total 38.2s，FAILS=[]（主仓工作区运行；worktree 需 `tools/mlvenv` 与 `tools/fsr4/tests` 等 gitignored 夹具的临时只读 symlink 才能跑全量 QA，4 个新增 probe 项本身在 worktree 直接可跑）。
- `git diff --check`：PASS。

## 限制

- 未解码 f00/f10；本次仅文案/测试硬化，不新增 f00/f10 语义。
- 不宣称 M8N/W2/W3/W4a 生产化或新设备证据；设备结果引用既有 notes（M8N PASS 20261229_004200、W2 FAIL 20261229_011000、W3 PASS 20261229_020500、W4a PASS 20261229_031000、B8 PASS 20261228_225426）。
- `artifacts/` 被 `.gitignore` 忽略，QA runner 更新在主仓未入 git；worktree 内复制为临时 ignored 文件已清理。
- 未改 `notes/xmnpu-v1-acceptance.md`/AGENTS/roadmap/验收阈值/合同冻结 SHA/其他批次文档；未触设备；未 push；未 ff main。
