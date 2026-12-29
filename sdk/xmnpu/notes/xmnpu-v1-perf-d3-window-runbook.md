# Q139 — v1-perf D3 单窗 A/B runbook（主机只读审计；已于 2026-12-29 由 ds 单窗执行，结果见 `notes/xmnpu-v1-perf-ab-d3-window-result.md`）

> 基线 main `4a1c3a4`（R152）；worktree `qwen/v1-perf-window-prep`。依据：Q22 协议、Q31/32 host-prep、Q34 结果审计、Q75 证据终审计、Q137 就绪。用户 m06165 已批准 D3；执行仍需 lead GO + ds 子代理（AGENTS §5 设备探针分工）。本文件是计划模板，不是结果。

## 1. 目标与范围（保守）
- 最小窗 = **googlenet f16 `tileir off vs on` 重跑**（唯一有真实优化变量的臂对；前窗 n=3 对差异在噪声内、未控频、单窗）。新数据、交替顺序、每臂 1 warmup + timed 3–5 对。
- **mnist 跳过**：前窗 base-vs-base 已两次验证管线，无优化变量、不增 A/B 信息；可选同窗 base-vs-base 噪声锚点（+2–4 min）。
- **验收 3 不能仅靠本窗改判 PASS**：对照对象「手写 FSR4 链」无同图同精度基线（roadmap §0:18；Q75 §4）；tileir 覆盖仅 1.08–1.57% 节点；单窗无跨窗复现。窗后最强表述 =「受控同精度 A/B 证据部分填补，验收 3 维持 PARTIAL」（除非 lead/用户裁决降级口径）。

## 2. 臂/指标/统计
- 两臂全同：模型 sha `7fe47aeb…`、输入 sha `0c354f66…`、runner R1c `e3fd69a2…`（显式 `--runner`；默认 runner `6cccfb7a…` 不支持 `--timing`，D6 保持 opt-in）、f16、timeout 设备 60/主机 240；仅 `--tile-backend` 不同。
- tileir 臂上机前须 `tileir_fallback=0` 且 `tile_elf!=None`（57 ops），否则无实质差异；e2e 自动追加 `--split-nodes 3000 --no-inspect`（5283>4096）。
- 统计：median 主、min/max 界；total_ms/launch_sync/sync/teardown/instantiate + device elapsed_s；host wall 分列不混算。精度门先于计时：e2e local+guard pass → device compare pass（atol/rtol 0.02）→ 两臂输出 sha 同（期望 `0ee0d6f4…`）。
- 频点：**推荐 ambient 不 hold**，每 run 前后记录 devfreq `cur_freq`，交替顺序抵消漂移；可选升级 = 临时 hold（`tools/npu/run_npu_1530.sh` 模式：`exec 9>/dev/npu_freq_qos_min`+4B LE 写、关 fd 约 1s 回退、两臂同频）。

## 3. 命令（未执行；TMPDIR=/vol1，PY=主仓 tools/mlvenv/bin/python）
- 夹具：worktree 缺 ignored `models/prepared`、`models/golden`、kernels 夹具 → 临时只读 symlink 主仓同名路径（用后清理；Q31/32 做法）。
- 预检（每臂）：`timeout 300 "$PY" tools/xmnpu_e2e_model.py --models googlenet --precision f16 --tile-backend <off|tileir> --local-only --work-root <tmp> --report-dir <tmp> --json`
- 设备（每 run；e2e 内置 flock/timeout/push/pull/compare）：`timeout 240 "$PY" tools/xmnpu_e2e_model.py --models googlenet --precision f16 --tile-backend <arm> --allow-extended-device --runner <主仓>/artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush --runner-timing --timeout 60 --remote-root /data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_d3/<run> --work-root <tmp> --report-dir <tmp> --json`
- 配对（host）：`"$PY" tools/xmnpu_perf_ab.py --base-timing <off device.log> --base-device-log <同> --opt-timing <on device.log> --opt-device-log <同> --out <report.json>`（无阈值 → not_evaluated）。
- 证据：全量放 ignored `artifacts/xmnpu/perf_ab_d3_window/`；小 JSON（stats 摘要+pair 报告）按 D7 提交 `models/reports/`。

## 4. 安全门
- 单设备单窗、串行 flock `.devlock`（e2e 内置）；rc≠0/timeout/健康异常 → fail-stop 不重试同窗；设备重启即停全部真机工作（AGENTS §2）。
- 前后核对 boot_id/root uid/runner sha（主机+设备）/.devlock/MemAvailable//data free；只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`；每 run 独立远端根、不覆盖既有 runner；窗后持锁 rm -rf 并复核；证据记 sha256。

## 5. 结论
- 最小窗：googlenet 2 warmup + 3 timed 对 = 6 run，设备 ~25s、主机 ~2 min/run，总窗 ~10–15 min（含预检/健康/清理）；可选 mnist 锚点 +2–4 min。
- 工具缺口：`xmnpu_p4_queue.py` 不透传 `--runner-*`（:889/:947 仅 runner_args_tail）→ 直接用 e2e device 模式；perf_ab 仅 host-only 无阈值；e2e 报告不内嵌 TIMING → 从 device.log 提取 `^TIMING ` 行配对。
- 风险：tileir 低覆盖 → 差异可能在噪声内（本身即发现）；ambient 频漂；n=3 为协议下限；证据 ~1GB ignored。Blocker：lead GO + ds 执行 + 设备可用。

---
_最后更新：2026-12-29（Q139，只读审计 + runbook 模板；未触设备、未改代码、未 push）。_
