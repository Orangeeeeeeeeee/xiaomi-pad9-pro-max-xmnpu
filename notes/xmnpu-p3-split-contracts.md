# P3 runner 预检/分段契约：主机测试补强

日期：2026-12-28。范围：**仅主机/离线测试，无生产代码改动，无设备/adb/su/NPU 操作**。
分支：`parent/p3-contract-tests`（基于 main `243a8f7`）。

## 1. 背景与结论

`notes/xmnpu-p3-runner-audit.md` 的 Next-1/2/3 是无需设备即可落地的健壮性项：

- Next-1：新增 host 测试锁 `reuse_handle_preflight` 公式/常量与 runner 源码关键字，不改生产码；
- Next-2：修复生命周期测试在含空格 `TMPDIR` 下的 out-list 假阴性；bundle 测试缺 mnist 时显式 SKIP；
- Next-3：新增 autosplit/guard/preflight/e2e staging 的阈值契约测试（阈值不变）。

本次三项均完成。阈值语义保持不变：`>4096` 节点触发自动分段，`--split-nodes 3000`，
`PLAN_LARGE_INSTANTIATE` 仍是 4096 以上的非阻塞、不可豁免 WARN。

Next-4（R1c shared-alias 设备 smoke）仍**未执行**，需要用户明确授权后才能持锁上设备；
本轮所有结果都不构成 R1c 设备验证。

## 2. 修改文件

- `tools/test_xmnpu_runner_preflight.py`
  - `test_runner_source_budget_contract`：压缩空白后断言 `tools/npu/src/xmnpu_kgraph_run.cpp`
    仍含 `reuse_fd_budget` / `reuse_handle_preflight` 的常量、公式（`seg_len*4+16`、子图 `64`）、
    `rc=12`、`not_checked` 文案等关键字，并校验 Python 镜像常量一致。
  - `test_budget_formula_boundaries`：覆盖 rlimit 边界（32768/129/128/127）、显式 budget、
    `open_fds + need == budget` 通过、`+1` 拒绝 rc=12、子图 need=64、`None/-1` 为 `not_checked`、
    `seg_len=0` 仍留 16 个 fd。
  - `test_preflight_uses_split_segments_for_budget`：4097 节点自动分段后按最大段 3000 估算 fd，
    runner args 为 `--split-nodes 3000 --no-inspect`。
- `tools/test_xmnpu_kgraph_runner_lifecycle.py`
  - 新增 `_space_free_tmp_root()`：out-list 用例的临时目录固定选无空格可写目录（优先 `/tmp`）。
    原因：out-list 是空白分隔格式（runner `load_list_file` 注释 "Paths must not contain spaces."），
    空格 TMPDIR 会截断路径，属测试 fixture 问题；未改 runner 解析器。
- `tools/test_xmnpu_kgraph_bundle.py`
  - 在 section 8 前检查 mnist fixture；缺失时打印 `SKIP sections 8-12` 与原因，仍运行 section 1-7，
    不伪造 PASS，失败计数为 0 时退出 0；fixture 存在时走完整 53 项。
- `tools/test_xmnpu_p3_split_contract.py`（新增）
  - 跨模块断言：compile/guard 阈值一致（4096/3000）；4096 不触发、4097 分 2 段（3000+1097）；
    `compute_plan_segmentation(node_threshold=4097)` 边界；preflight 4096/4097 的 runner args 与
    `handle_budget.segment_nodes/need`；e2e `stage_device_artifacts` 4096/4097 的 args 与 manifest；
    guard 4096 静默、4097 WARN 且不可豁免、提示包含 `split-nodes 3000`。
  - 依赖仓库 `artifacts/` 下的 ELF（guard 校验 `asm_kernels.elf`）；在独立 worktree 本地运行时
    需临时链接主仓 `artifacts/`（见 §4），集成到主仓后直接运行。

## 3. 测试证据（全部主机/离线）

| 命令 | 结果 |
| --- | --- |
| `tools/mlvenv/bin/python tools/test_xmnpu_runner_preflight.py` | 17/17 PASS（含 3 个新测试） |
| `TMPDIR="/tmp/xmnpu tmp test" tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_lifecycle.py` | 4/4 PASS（含空格 TMPDIR） |
| 同上，默认 TMPDIR | 4/4 PASS（修复后未回归） |
| `tools/mlvenv/bin/python tools/test_xmnpu_kgraph_bundle.py`（有 mnist） | 53/53 PASS |
| 同上（无 mnist，worktree 未链接 fixture） | 31 passed, 0 failed, `SKIP sections 8-12 (missing mnist fixture)` |
| `tools/mlvenv/bin/python tools/test_xmnpu_p3_split_contract.py` | 16/16 PASS |
| `tools/mlvenv/bin/python tools/test_xmnpu_p3_autosplit.py` | 16/16 PASS（unittest） |
| `tools/mlvenv/bin/python -m unittest -q tools/test_xmnpu_guard.py -k TestLargePlanAdvisory` | 4/4 PASS |

说明：worktree 本地运行时临时建立了 `artifacts -> 主仓/artifacts`、`models/prepared -> 主仓/models/prepared`
未跟踪链接；未提交，测试后移除。主仓本身自带这些资产，无需链接。

## 4. 观察与限制

- Python 镜像 `_compute_reuse_fd_budget(reuse_fd_budget=0)` 返回 0，而 C++ 仅对 `>0` 视为显式设置
  （0 走默认 32704）。这是既有 0 边界差异，本轮未改生产码，以免扩大范围；调用方不应传 0 表达默认。
- `PLAN_LARGE_INSTANTIATE` 的 7081/1622452 观测上限仍由 guard 与 `test_xmnpu_p3_autosplit.py` 覆盖；
  本轮只锁阈值与联动，不改变单次 instantiate 安全上限。
- 未做设备运行；R1c（`--reuse-stream` + 新建 shared alias）仍需单独授权与设备锁。
- 未 push、未改 main；分支等待批次集成/回归。
