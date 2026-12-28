# xmnpu 性能 A/B 报告工具（host-only）

> Q23 产物，分支 `qwen/v1-perf-ab-tool`。仅主机离线：不触设备、不联网、不 push。
> 设计依据：`notes/xmnpu-v1-perf-ab-protocol.md`（Q22，commit `83c9905`）§3/§4/§6。

## 1. 用途

解析两个 arm（base/opt）的既有性能日志并生成 `xmnpu.perf_ab.v1` 对比报告 JSON：

- **runner timing**：日志中所有 `TIMING {json}` 行（schema `xmnpu.runner.timing.v1`，
  见 `tools/npu/src/xmnpu_kgraph_run.cpp` 的 `emit_timing`）；坏行/非 JSON/缺必需字段
  （`total_ms`/`phases`）记录 warning 并跳过，绝不崩溃；`FRAME_TIMING`/`REUSE_TIMING`/
  `BATCH_TIMING` 行不会被误匹配（只认行首 `TIMING`）。
- **device.log**：复用 `tools/xmnpu_bench.py` 的 `parse_device_log`（未改动该文件），
  提取 `instantiate_ms_sum` / `sync_ms_sum` / `graph_launch_avg_ms` 等 device core 指标。
- **metadata**：调用方 JSON 透传（精度、plan_sha256、频点等），工具不篡改、不补造；
  无数据一律标 null。

## 2. 接口

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/qwen_perf_ab_tool"  # 本工具所在 worktree
"/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python" tools/xmnpu_perf_ab.py \
    --base-timing base_timing.log --base-device-log base_device.log \
    --opt-timing opt_timing.log --opt-device-log opt_device.log \
    [--base-metadata base_meta.json] [--opt-metadata opt_meta.json] \
    [--max-regression-pct 5.0] [--min-speedup 1.0] \
    --out report.json        # 缺省打印到 stdout
```

注：worktree 内无 `tools/mlvenv`（未跟踪目录），须用主仓 venv 绝对路径运行；
集成进 main 后可直接用相对路径 `tools/mlvenv/bin/python`。

Python API：`parse_runner_timing(text)`、`parse_device_log_text(text)`、
`build_arm(...)`、`build_comparison(base, opt)`、`evaluate_verdict(...)`、`build_report(...)`。

退出码：0 成功；非零 = 输入文件缺失/不可读、或任一臂 timing 无有效 TIMING 记录（清晰报错，不生成报告）。

## 3. 报告 schema（`xmnpu.perf_ab.v1`）

顶层字段：`schema`、`protocol_version`（"1.0"）、`generated_at`、`executed:false`、
`device_access:false`、`arms[2]`、`comparison`、`verdict`、`warnings`、`limitations`。

每个 arm：`arm_id`、`label`、`metadata`（透传）、`inputs`（输入文件路径）、
`timing`（`record_count`、`total_ms_stats`（全部记录 median/min/max）、`primary_*`
（首条记录的阶段 ms/counters）、`records`）、`device`（parse_device_log 摘要 +
`stats_instantiate_ms`/`stats_sync_ms`）、`stats`。

`comparison` 指标分列（device core 层与 runner 层不混算，协议 §3）：
`device.instantiate_ms_sum`、`device.sync_ms_sum`、`device.graph_launch_avg_ms`、
`runner.total_ms`、`runner.launch_sync_ms`、`runner.sync_ms`、`runner.launch_ms`、
`runner.instantiate_phase_ms`；每项含 `{base, opt, delta, delta_pct, speedup}`，缺数据为 null。

`verdict`：默认 `status:"not_evaluated"`、`gate_evaluated:false`（门禁口径未定，
工具不自创默认阈值）。仅当显式传 `--max-regression-pct` / `--min-speedup` 时评估
pass/fail，门禁指标为上述三个 device core 指标，`thresholds.source:"caller_supplied"`
写明阈值来源。

## 4. 测试

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/qwen_perf_ab_tool"
"/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python" tools/test_xmnpu_perf_ab.py
```

结果：**17/17 通过**（2026-12-28，mlvenv Python）。覆盖：TIMING 多行/多阶段解析、
坏行/空输入（warning 不崩溃）、device.log 解析、A/B delta/speedup 计算、缺指标标 null、
默认 not_evaluated、显式阈值 pass/fail、min_speedup fail、CLI 端到端（tmpdir 合成日志）、
schema 字段、缺文件/空输入非零退出。全部合成 fixture，不触设备、不依赖大夹具。

## 5. 限制

- 工具**不产生任何设备数据**（`executed:false`、`device_access:false`）；计时日志须由
  手动设备命令（协议 §4 模板）或未来工具扩展产生。
- **门禁口径需用户/lead 裁决**：默认不评估；阈值必须调用方显式传入。
- 未接入 `xmnpu_e2e_model.py` / `xmnpu_p4_queue.py` 的自动计时执行：`p4_queue` 仍不透传 `--timing`/`--iters`；e2e 已于 Q25（main `3ad1cb4`）支持 `--runner-*` 透传，但本工具仍只解析既有日志、不驱动 e2e/p4_queue。
- 多 TIMING 行时 runner 阶段指标取首条记录、`total_ms` 取全部记录 median；
  cold/warm 分离需调用方在 metadata 中声明。
- 精度/哈希一致性不在本工具内校验：须先由 compare 步骤（逐位/容差）通过后再生成计时报告。

## 6. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/qwen_perf_ab_tool"
git log --oneline -1                      # 本分支提交
tools/mlvenv/bin/python tools/test_xmnpu_perf_ab.py   # 17/17
# 端到端示例（合成日志，见测试 TestCli）：
"/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python" tools/xmnpu_perf_ab.py \
    --base-timing <f> --base-device-log <f> --opt-timing <f> --opt-device-log <f> --out <json>
```

---
_最后更新：2026-12-28（Q23；host-only 工具 + 测试 + 本笔记；未触设备、未 push）。_