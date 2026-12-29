# xmnpu v1-perf D3 单窗 A/B：googlenet f16 tileir off vs on
> 2026-12-29 | **PASS**（8/8 run 正常；精度/输出/健康/清理全过）| worktree `.worktrees/ds_v1_perf_ab_d3`，分支 `ds/v1-perf-ab-d3` @`5c27301` | 证据 ignored `artifacts/xmnpu/perf_ab_d3_window/`（1.2G/3761 文件；`reports/d3_stats.json`、`reports/d3_window_summary.json`、`reports/perf_ab/pair{1,2,3}.json`）
## 固定条件与预检
- 模型 googlenet sha `7fe47aeb…`、输入 `0c354f66…`、golden `f529c1c1…`、runner R1c 显式 `--runner` `e3fd69a2…`（246888 B，sha 设备/主机复核一致）；f16 atol/rtol 0.02；timeout 设备 60s/主机 240s；e2e 自动 `split-nodes 3000`/`no-inspect`；mnist 跳过。
- local-only 预检两臂 PASS（首试缺 `conv_raw` symlink 报 `E_ELF_MISSING convSplitHW.elf`，证据留 `preflight_attempt1_missing_elfs/`，补只读 symlink 后重跑）：off plan `0fd768a7…`/tileir_ops 0；tileir plan `b89729e8…`/tileir_ops 57/tileir_nodes 57/tileir_fallback 0/tile_elf `tile_c28ec5ad19bc.elf` 37144 B sha `7bbb9027…`；两臂 guard/local 均 PASS（local max_abs 0.0004986226558685303、max_ulp 6、fail 0）。
## 设备执行与顺序
- 顺序（2 warmup + 3 timed 对 = 8 run；交替 off/on、on/off、off/on；runbook“6 run”按 6 timed run 计）：`warm_off→warm_on→p1_off→p1_on→p2_on→p2_off→p3_off→p3_on`。每 run 独立远端目录 `/data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_d3/<run>`，e2e 内置 flock；e2e rc 全 0、device rc 全 0、无超时、输出比对全过。
- 设备 `192.168.233.158:5555`；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`（前后一致）；root `uid=0(root) context=u:r:ksu:s0`；窗后 MemAvailable 7033788 kB、/data 174G 空。
- 频点 ambient 不 hold、未写 `/dev/npu_freq_qos_min`；8 run 前后 devfreq cur_freq 全 440000000 Hz，governor `npu_freq_qos`，available 440/620/850/1094/1280/1530 MHz；窗前/窗后无其他 xmnpu_kgraph_run/flock 进程。
## 计时（n=3 timed，median/min/max；host wall、compile 分列）
| 指标 | off (p1_off,p2_off,p3_off) | tileir on (p1_on,p2_on,p3_on) | on−off |
|---|---|---|---|
| total_ms | 4592.996 / 4556.363 / 4738.290 | 4732.074 / 4607.652 / 4743.639 | +139.078 (+3.03%, ratio 1.030) |
| launch_sync_ms | 187.788 / 186.955 / 188.390 | 188.282 / 187.116 / 188.630 | +0.494 (+0.26%) |
| sync_ms | 187.297 / 186.385 / 187.900 | 187.591 / 186.640 / 187.840 | +0.294 (+0.16%) |
| teardown_ms | 1473.102 / 1472.080 / 1486.039 | 1471.717 / 1456.200 / 1478.232 | −1.385 (−0.09%) |
| instantiate_ms | 750.131 / 749.779 / 763.335 | 745.397 / 738.664 / 750.829 | −4.734 (−0.63%) |
| device elapsed_s | 4.711 / 4.669 / 4.852 | 4.839 / 4.722 / 4.869 | +0.128 (+2.72%) |
| host wall ms（分列） | 81323 / 79902 / 82773 | 82220 / 82187 / 82489 | +897 (+1.10%) |
| compile_ms（分列） | 961.89 / 961.48 / 1000.15 | 1027.26 / 1012.40 / 1048.88 | +65.37 (+6.80%) |
- 配对（`xmnpu_perf_ab.py`，base=off/opt=on，无阈值→`not_evaluated`）：pair1（off 先）total −6.216 ms、pair2（on 先）total +51.289、pair3（off 先）total +150.643；3 对中 2 对 on 慢，符号不一致且组内极差（off 181.9 / on 136.0 ms）≥ 中位差 → 噪声级，单窗不能断言显著或退化。
- 其他相位（median）：plan_parse 489.130→630.599、alloc 398.260→489.989（on 慢，首对 p1 偏高）；post_fnv 1477.341→1463.710、graph_destroy 1327.031→1322.675、buffer_free 146.240→144.133。
## 输出/精度、限制与清理
- 8 run 输出 prob_1（6112 B）sha 全 `0ee0d6f40f6226adf498fbda93385e5770857f420897047dd417a39cc5b8c8f5`（期望一致）；device compare 全 PASS：max_abs 0.0004986226558685303、max_ulp 6、fail_count 0、NaN 0。
- 限制：单窗 n=3/arm；ambient 未 hold（cur_freq 恒 440 MHz 但无控频）；tileir 覆盖 57 ops（约 1.08% 节点），差异可能被首对/环境噪声淹没；host wall 含本地编译+guard+CPU interpret+push（本窗约 80–83 s/run，非设备耗时）；不能据此改判验收 3（仍 PARTIAL）。
- 窗后持锁 `rm -rf` 仅本轮远端前缀（rc=0，目录已不存在）且无残留进程；worktree 7 个临时只读 symlink 已清理、git 干净；未改代码/工具/guard/阈值/SDK/AGENTS/roadmap，未 push/未合 main。
- 复现：worktree 建只读 symlink（`models/prepared`、`models/golden/googlenet.npz`、`artifacts/xmnpu/{kernels,tile,conv_raw,quantraw}`、`artifacts/mac-analysis/kernels`）；先按 runbook §3 两臂 `--local-only` 预检；`PY`=主仓 `tools/mlvenv/bin/python`、`TMPDIR=/vol1`，逐 run 交替执行：
  `timeout 240 "$PY" tools/xmnpu_e2e_model.py --models googlenet --precision f16 --tile-backend <off|tileir> --allow-extended-device --runner "$MAIN/artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush" --runner-timing --timeout 60 --remote-root /data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_d3/<run> --work-root "$EV/runs/<run>" --report-dir "$EV/reports/<run>" --json`
  （`MAIN`=主仓、`EV=artifacts/xmnpu/perf_ab_d3_window`；串行 fail-stop 脚本 `logs/run_device_window.sh`，stats `logs/analyze_window.py`，配对 `reports/perf_ab/pair*.json`）
