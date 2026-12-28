# xmnpu E2E runner 参数透传（--runner-* 安全子集）

日期：2026-12-28 · 分支：`qwen/v1-e2e-runner-flags`（基于 main `532a825`）· 范围：仅主机/离线，未触设备、未 push

## 用途

`tools/xmnpu_e2e_model.py` 的 `stage_device_artifacts()` 负责构建 `staging["runner_args"]`，
`run_device()` 将其原样传给设备 runner `xmnpu_kgraph_run`。此前 CLI 没有 timing/iters/reuse 透传，
同精度性能 A/B 需手工拼设备命令。本次改动给 CLI 增加 6 个安全 runner 参数，按确定顺序透传到设备命令；
**默认行为与之前完全一致**（不给任何参数时 `runner_args` 逐字节不变，既有测试原样通过）。

## CLI 参数与校验规则

| CLI 参数 | 设备 runner 参数 | 校验 |
|---|---|---|
| `--runner-timing` | `--timing`（输出 TIMING JSON 行，opt-in） | bool |
| `--runner-iters N` | `--iters N`（迭代次数） | 正整数 >= 1（拒 bool） |
| `--runner-reuse N` | `--reuse N`（R1 常驻帧） | 正整数 >= 1；与 `--runner-frames` 互斥 |
| `--runner-frames N` | `--frames N`（reuse 路径帧数） | 1..1000000；与 `--runner-reuse` 互斥 |
| `--runner-reuse-stream` | `--reuse-stream`（R2 stream 复用） | 必须同时给 `--runner-reuse N` 或 `--runner-frames N` |
| `--runner-quiet` | `--quiet`（抑制 per-node/alloc/elf 日志） | bool |

额外主机侧校验（镜像 runner 硬约束，避免无谓的设备端失败）：
- 给 reuse/frames 且同时给 `--runner-iters` 时，iters 必须为 1（runner 会报 `--reuse/--serve requires --iters 1 (default)`）。
- 非法值/非法组合：CLI 经 `ap.error` 退出码 2（stderr 含 `E_RUNNER_ARGS`）；staging 函数在任何写盘前抛
  `ModelE2EError(E_RUNNER_ARGS)`（fail-closed，无残留 staging 目录）。

## 用法示例

```bash
# 离线本地验证 + timing 透传（不触设备）
tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models <id> --local-only \
    --runner-timing --runner-iters 1

# 性能 A/B：timing + 4 常驻帧 + stream 复用 + quiet（device 为默认模式，需设备持锁，本任务未执行）
tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models <id> \
    --runner-timing --runner-iters 1 --runner-reuse 4 --runner-reuse-stream --runner-quiet

# 多迭代 timing（无 reuse）
tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models <id> --local-only \
    --runner-timing --runner-iters 10
```

模式说明：`--dry-run` → dry_run；`--local-only` → local；都不给 → device（默认）。
`--runner-*` 参数最终作用于设备命令（`run_device` → `xmnpu_kgraph_run`）；dry_run/local 模式不执行设备命令。

flags 按确定顺序追加在 `--in-file/--out-file/--split-nodes` 之后：
`--timing`、`--iters N`、`--reuse N` 或 `--frames N`、`--reuse-stream`、`--quiet`。
大 in 参数 `--in-list` 重写分支经 `other_args` 保留这些非 in-file 参数。

## 实现要点

- 新增模块级 `_runner_extra_args(runner_timing=False, runner_iters=None, runner_reuse=None,
  runner_frames=None, runner_reuse_stream=False, runner_quiet=False) -> List[str]`：校验后按固定顺序生成 flags；
  全默认返回 `[]`。错误码统一 `E_RUNNER_ARGS`（`ModelE2EError`）。
- `stage_device_artifacts(...)` 新增 6 个可选关键字参数（默认 False/None，旧调用完全兼容）；
  函数最顶部先校验（任何写盘前），flags 在 `--split-nodes` 块之后追加。
- `run_case(...)` 新增同样 6 个可选参数并传给 staging；CLI 解析后 `main()` 先经 `_runner_extra_args`
  校验（失败 `ap.error` 退出码 2），再传入 `run_case`。
- `run_device`/`build_device_command` 无需改：`_SAFE_ARG_RE`（`^[A-Za-z0-9_.\-/:]+$`）允许所有新 token，无 flag 白名单。

## 安全边界

- 只暴露 runner 安全子集；**不**透传实验/高风险参数：`--reuse-subgraph`、`--reuse-subgraph-no-barrier`、
  `--reuse-subgraph-no-cache-flush`、`--reuse-fd-budget`、`--reuse-progress`、`--reuse-preload`、
  `--frame-seed`、`--clobber-after-add` 等。
- 默认调用（不给 `--runner-*`）设备命令与旧版逐字节一致，无回归风险。
- `--runner-reuse` 与 `--runner-frames` 设为互斥（runner 允许同给但要求一致）；CLI 取更严格选项避免歧义。
- 本改动仅主机/离线测试（FakeDevice mock）；**未运行任何 adb/ssh 设备命令，未做真机验证**。

## 测试

`tools/test_xmnpu_e2e_model.py` 新增 5 个测试（不改既有断言）：
- `test_runner_flag_defaults_unchanged`：默认 `runner_args` 与旧版逐字节一致，无新 token，manifest 一致；
- `test_runner_flags_reach_device_command`：4 组合（timing+iters+quiet / frames+stream / 仅 reuse / 全参数）
  均出现在 FakeDevice 执行的最终命令里，位于 `--out-file` 之后、顺序固定；
- `test_runner_flags_survive_in_list_rewrite`：大 in 参数 `--in-list` 重写分支保留 flags；
- `test_runner_flag_validation_rejects_bad_combos`：iters<=0、reuse<=0、frames 越界、reuse+frames 同给、
  stream 无 reuse/frames、reuse+iters!=1、非整数 → `E_RUNNER_ARGS`；staging fail-closed 无残留目录；
  CLI 非法参数退出码 2；
- `test_run_case_runner_flags_device_passthrough`：`run_case(mode=device)` 全管线把 flags 透传到最终命令。

结果（worktree，主机/离线，夹具经主根符号链接补齐）：
- `tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py`：**34/34 通过**（含 5 个新测试）。
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py`：**26/26 通过**（QA 不导入 `xmnpu_e2e_model`，grep 验证）。

## 限制与遗留问题

- TIMING 行与 reuse/frames 的**真机行为未验证**（本任务仅主机/离线，未触设备）。真机验证需 lead 按真机持锁流程另行安排。
- QA 26 项不导入 `xmnpu_e2e_model`，本改动不影响 QA 套件；QA 通过作为回归底线证据。
- worktree 缺 gitignore 夹具（`artifacts/`、`models/prepared/`、`models/golden/*.npz`、`tools/fsr4/tests/*.npz`、
  `tools/npu/out/`、`tools/mlvenv/`）；测试时经主根目录临时符号链接补齐，测后删除。首次 worktree 运行曾因此
  出现 7 个 e2e / 9 个 QA 环境性失败，补齐夹具后全绿。