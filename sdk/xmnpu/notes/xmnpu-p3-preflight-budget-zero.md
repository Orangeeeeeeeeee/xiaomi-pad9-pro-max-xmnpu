# xmnpu_runner_preflight：reuse_fd_budget=0 语义对齐（Q19）

日期：2026-12-28；分支 `qwen/preflight-budget-zero`（worktree `.worktrees/qwen_fd_budget_zero`）；仅主机/离线，未触设备。

## 问题

C++ runner 的 `reuse_fd_budget()`（`tools/npu/src/xmnpu_kgraph_run.cpp:2048`）：

```cpp
static uint64_t reuse_fd_budget(const GraphOpts &o) {
    if (o.reuse_fd_budget > 0) return o.reuse_fd_budget;
    uint64_t cap = 32768;
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY &&
        (uint64_t)rl.rlim_cur < cap)
        cap = (uint64_t)rl.rlim_cur;
    return cap > 128 ? cap - 64 : cap / 2;
}
```

`GraphOpts.reuse_fd_budget` 默认即为 0（`tools/npu/src/xmnpu_kgraph_run.cpp:837`），CLI `--reuse-fd-budget` 经 `parse_u64` 解析（`:3451-3452`）。因此显式传 0 等价于“未设置”，走 rlimit/默认回退（cap=32768，`cap > 128 ? cap-64 : cap/2`）。

而 Python 镜像 `tools/xmnpu_runner_preflight.py` 的 `_compute_reuse_fd_budget()` 原来对显式 0 直接 `return int(reuse_fd_budget)`（返回 0），导致 host preflight 预测 budget=0，只要提供 `open_fds` 几乎必然误报 `rc=12`（budget_exceeded），与 runner 实际行为不一致。

## 修复点

`tools/xmnpu_runner_preflight.py`（最小改动，未动其他逻辑）：

1. `_compute_reuse_fd_budget(rlimit_nofile=None, reuse_fd_budget=None)`：显式 `reuse_fd_budget=0` 视为未设置，落入 rlimit/默认回退路径（镜像 C++ 的 `if (o.reuse_fd_budget > 0)` 判断）；负数/非整数（含 bool）仍抛 `RunnerPreflightError`；`None` 与正整数覆盖行为不变。
2. 错误提示改为 `reuse_fd_budget must be 0 (unset) or a positive integer`，docstring 说明 0=未设置语义。
3. CLI `--reuse-fd-budget` 补充 help 文本（0 means unset）。

`preflight()` 的校验分支与 `check_handle_budget` 经同一函数自动获得新语义，无需单独改动。注意既有行为：`preflight()` 对负数 `reuse_fd_budget` 会从 `check_handle_budget` 处直接抛出 `RunnerPreflightError`（校验分支捕获记录 issue 后，budget 计算仍会再抛），本次保持不变。

## 测试

`tools/test_xmnpu_runner_preflight.py` 新增 4 个测试（共 18 个）：

- `test_reuse_fd_budget_zero_means_unset`：`reuse_fd_budget=0` → 32704（默认 cap-64）；`rlimit_nofile=1000, reuse_fd_budget=0` → 936；边界 `rlimit_nofile=128` → 64（cap/2）、`129` → 65；`None` 与正整数覆盖行为不变。
- `test_reuse_fd_budget_invalid_values`：-1、-32、1.5、"5"、True 均抛 `RunnerPreflightError`。
- `test_preflight_reuse_fd_budget_zero_ok`：`preflight(_plan(4), reuse_fd_budget=0, open_fds=0)` → ok=True、rc=0、`handle_budget["budget"]==32704`、status="ok"；带 `rlimit_nofile=1000` → budget=936、ok=True、rc=0。
- `test_preflight_reuse_fd_budget_negative_rejected`：`preflight(_plan(2), reuse_fd_budget=-1)` 抛 `RunnerPreflightError`。

命令（worktree 内、自包含；TMPDIR 用后已清理）：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/qwen_fd_budget_zero"
TMPDIR="/vol1/1000/DeepSeek 工作区/小米Pad项目/.tmp_qwen_fdzero" \
  "/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python" \
  tools/test_xmnpu_runner_preflight.py
```

结果：**18/18 PASS**（含原有 14 个测试全部通过）。

顺带回归 `tools/test_xmnpu_p3_autosplit.py`：新建 worktree 缺 `artifacts/` 与 `models/prepared/` 夹具，首跑 16 项中 2 failures + 3 errors + 1 skipped（`xmnpu_compile` 编译错误码断言被缺资产带偏，如 `E_MODEL_PARSE != E_ATTR_VALUE`）。在 worktree 内临时建立未跟踪只读链接（`artifacts -> 主仓 artifacts`、`models/prepared -> 主仓 models/prepared`）后重跑，**16/16 OK**（exit 0）；该失败为缺夹具所致，非 main 既有回归。临时链接用后已清理，未提交；同环境重跑 `test_xmnpu_runner_preflight.py` 仍 18/18 PASS。

## 限制

- 仅主机/离线验证；未触设备/adb/NPU，未在真机 runner 上实测 `--reuse-fd-budget 0`（C++ 语义来自源码阅读）。
- 未改 guard/ELF/阈值；未 push；未提交临时文件/大文件。