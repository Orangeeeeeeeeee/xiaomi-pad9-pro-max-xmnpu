# xmnpu v1.0 同精度设备性能 A/B 单窗：googlenet f16 tileir off vs on（协议阶段）

> 日期：2026-12-28（Asia/Shanghai）。worktree：`.worktrees/ds_perf_ab_mnist`；分支：`ds/v1-perf-ab-mnist`；基线 `main` `3ad1cb4`；保持前序 mnist 提交 `25faa5b` 历史。
> **结论：主机两臂编译/本地校验通过，设备 8 次执行（2 次 warmup + 3 对 timed，交替顺序）全部正常完成，证据链/持锁/健康/清理通过。本窗口只验证 googlenet f16 tileir off vs on 的单窗协议与可复现性；不是验收 3 PASS，也不能据此宣称 tileir 性能无退化或更快。**

## 1. 范围与授权

- Lead 批准的单窗任务：googlenet f16 `tileir off vs on`，同模型/同输入/同精度/同 runner；无优化/复用参数；不改编译器、guard 或 runner；不启用手写 FSR4/xnnl/ORT GPU；不执行 densenet121；不 push；只新增本 note。
- 安全约束（AGENTS §2）：设备 `192.168.233.158:5555`；只用 `/data/local/tmp/fsr4_npu` 与 `/tmp`；不写系统分区/系统库；不重启、不改频/热节点；真机命令串行持 `/data/local/tmp/fsr4_npu/.devlock`（flock）并带 `timeout`；异常即停、保留证据、不重试。
- 协议依据：`notes/xmnpu-v1-perf-ab-protocol.md`（Q22）；主机准备参考 Q31 `notes/xmnpu-v1-perf-ab-host-prep.md` §3.2/§3.3；mnist 单窗见 `notes/xmnpu-v1-perf-ab-mnist.md`。

## 2. 主机准备（host-only）

### 2.1 夹具与输入

- worktree 的 ignored `artifacts/mac-analysis/kernels/` 内**完整复制**了 66 个 stock kernel（清单 `logs/stock_kernels_sha256.txt`，66 行，sha256 `bbd1018b5db04a047a6b5de4216b3f1b0f5834e08a195e10865adc374465c1b4`）；其中 `elf22_DemoAddKernel.elf` sha256 `fdb457e0fc75d85d6914e2bc4c1115c1a6f72e1e3a08a214b638260217c6aa84`，排除了 Q31 所述“缺 elf22 导致 tileir 静默回退”的风险。
- 生成的 9 个 ELF 夹具（`dense_cvt.elf`、`asm_kernels.elf`、`asm_param.elf`、`demo_add_f32_{add,copy,max,min,mul,sub}.elf`）运行期间通过只读临时 symlink 指向主仓 `artifacts/xmnpu/kernels`、`artifacts/xmnpu/tile`；`models/prepared`、`models/golden/googlenet.npz` 亦为临时只读 symlink。**完成后已全部清理 symlink**；`artifacts/mac-analysis/kernels`（66 文件）保留在 ignored artifacts 中。
- 模型 `models/prepared/googlenet.onnx` sha256 `7fe47aeb8203eedbcbfc85f63ec86c2c3e5bc86f58c57c5937ee2e38552ed355`；golden `models/golden/googlenet.npz` sha256 `f529c1c11105a91801d97c87c62e3540f52b112c6dcbcb9be307f61e42be09b8`；输入 `data_0` sha256 `0c354f66694c79143f5f45844efa60381c2766fae0dc09fe0453d09285c409f8`（payload 1605632 B）。
- 首次 off 主机尝试因缺上述 9 个生成 ELF 在 guard 阶段失败（rc=1，missing=616，evidence 保存在 `reports/host_off_attempt1_missing_elfs/` 与 `logs/host_off_attempt1_missing_elfs.*`）；补齐临时 symlink 后重跑通过，未在主机准备未通过时触设备。

### 2.2 两臂主机命令

```bash
PY="/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python"
timeout 300 "$PY" tools/xmnpu_e2e_model.py --models googlenet --precision f16 \
  --tile-backend off    --local-only \
  --work-root artifacts/xmnpu/perf_ab_googlenet/runs/host_off \
  --report-dir artifacts/xmnpu/perf_ab_googlenet/reports/host_off --json
timeout 300 "$PY" tools/xmnpu_e2e_model.py --models googlenet --precision f16 \
  --tile-backend tileir --local-only \
  --work-root artifacts/xmnpu/perf_ab_googlenet/runs/host_tileir \
  --report-dir artifacts/xmnpu/perf_ab_googlenet/reports/host_tileir --json
```

### 2.3 主机结果

| 项目 | off 臂 | tileir 臂 |
|---|---|---|
| report status / ok | pass / True | pass / True |
| plan_sha256 | `0fd768a73ce0350d6dc68a70108b7c96aaa21cc748c23600975101b2d77f6f2a` | `b89729e8766096dccc236d3f0dc7e982d0e9fb7b9f28a377b00245c4c950a995`（不同） |
| plan_bytes / plan nodes / split_nodes | 3070977 / 5283 / 3000 | 3071933 / 5283 / 3000 |
| tileir_ops / tileir_nodes / tileir_fallback / tile_ops | 0 / 0 / 0 / 115 | **57 / 57 / 0** / 115 |
| tile_elf | None | `tile_c28ec5ad19bc.elf`，37144 B，sha256 `7bbb902738b942ac6df2680a470443cb2e891e05b1e9d258f64ec795663db32f` |
| guard | PASS；targets=16、elfs=15、missing=[]、errors=0、warnings=1（`PLAN_LARGE_INSTANTIATE`）、waived=1974 | PASS；targets=17、elfs=16、missing=[]、errors=0、warnings=1、waived=2524 |
| local interpret (golden) | PASS；max_abs `0.0004986226558685303`，max_ulp 6，fail 0 | PASS；max_abs `0.0004986226558685303`，max_ulp 6，fail 0 |
| compile_ms / interpret_ms | 1104.24 / 1508.931 | 1006.57 / 1750.782 |
| staging in_files / in_arg_bytes | 282 / 25065 | 282 / 25065 |
| report sha256 | `8f4e37c7f85cabf9c7941b2e098d997db3ee3c122d026c77d199f00318093009` | `01bc375939dcde7c23de09e04b96a2d7bf49017d882b7e4804862cb723770d0c` |

- 两臂 local-only 均 `local_pass=True, guard_pass=True`；tileir 臂确实生效（57 ops、0 fallback、plan 与 off 不同、生成 tile ELF），满足上机前置条件。

## 3. 设备执行

### 3.1 设备前检查

- `adb -s 192.168.233.158:5555 get-state` = `device`；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；uptime ≈929710.05 s；`su -c id` = `uid=0(root) ... context=u:r:ksu:s0`；`.devlock` 存在；专用远端根 `.../m1_e2e_perf_ab_googlenet_r1` 当时不存在；无残留 `xmnpu_kgraph_run` 进程。
- runner 固定使用**主仓** `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`（worktree 无该 ignored 产物）：246888 B，sha256 `e3fd69a295fd3315194f69e8f1bddc662297b0ce6265a2fedf0fdf21d904cefe`；不覆盖设备既有 runner。e2e 将 runner 与 plan/elf/inputs 复制到每个 run 独立的远端目录。

### 3.2 单窗命令

host 端（每个 run 一条；无 `--runner-iters`/reuse/frames/quiet）：

```bash
timeout 240 "$PY" tools/xmnpu_e2e_model.py --models googlenet --precision f16 \
  --tile-backend <off|tileir> --allow-extended-device \
  --runner /vol1/1000/DeepSeek\ 工作区/小米Pad项目/artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush \
  --runner-timing --timeout 60 \
  --work-root artifacts/xmnpu/perf_ab_googlenet/runs/r1c_<run> \
  --report-dir artifacts/xmnpu/perf_ab_googlenet/reports/r1c_<run> \
  --remote-root /data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_googlenet_r1/<run> --json
```

e2e 在 5283 nodes > 4096 时自动给 runner 追加 `--split-nodes 3000 --no-inspect`。实际设备命令（每次 `flock` 持锁、`timeout 60`）：

```text
su -c "{ flock -x 0; cd <remote>/<run>/googlenet && \
  LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 \
  timeout 60 <remote>/<run>/xmnpu_kgraph_run --plan plan.xkg --elf-dir elfs \
  <282 个 --in-file ...> --out-file v_prob_1:outputs/out_0.bin \
  --split-nodes 3000 --no-inspect --timing; } 0< /data/local/tmp/fsr4_npu/.devlock"
```

- 实际顺序：`warm_off` → `warm_on` → `p1_off` → `p1_on` → `p2_on` → `p2_off` → `p3_off` → `p3_on`（两臂各 1 次 warmup；timed 配对顺序 off-first / on-first / off-first）。每 run 单独 e2e 进程、独立远端根，外层 timeout 240 s、runner timeout 60 s，全部在 `.devlock` flock 内串行执行；不写频/热节点、不改系统文件。
- 首次 `tileir on`（warm_on）及后续所有 timed run 均无异常；未触发 fail-stop。每 run 后做 adb 状态/boot_id/root/`ps` 检查并核验 report、compare 与 TIMING；辅助脚本 `logs/run_device_window.sh` 留在 ignored 证据目录（未提交）。

## 4. 实测结果（n=3 对 timed）

### 4.1 每 run 结果

`host wall` 含每次 e2e 的重新编译、local interpret、staging/push/pull；`device elapsed` 为 e2e `steps[run].elapsed_s`。

| run | arm | phase | order | e2e/device rc | host wall ms | device elapsed s | total_ms | launch_sync | sync | teardown | output sha256（前16） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| warm_off | off | warmup | 1 | 0/0 | 21586 | 4.422 | 4315.169 | 185.763 | 184.926 | 1416.892 | `0ee0d6f40f6226ad`… |
| warm_on | tileir | warmup | 2 | 0/0 | 21971 | 4.820 | 4714.187 | 187.305 | 186.730 | 1417.034 | `0ee0d6f40f6226ad`… |
| p1_off | off | timed | 3 | 0/0 | 20572 | 3.911 | 3793.528 | 188.700 | 188.189 | 1320.301 | `0ee0d6f40f6226ad`… |
| p1_on | tileir | timed | 4 | 0/0 | 21851 | 4.001 | 3889.237 | 188.191 | 187.507 | 1334.047 | `0ee0d6f40f6226ad`… |
| p2_on | tileir | timed | 5 | 0/0 | 21937 | 4.826 | 4705.603 | 186.883 | 186.303 | 1431.581 | `0ee0d6f40f6226ad`… |
| p2_off | off | timed | 6 | 0/0 | 20792 | 4.810 | 4702.063 | 187.507 | 186.963 | 1415.291 | `0ee0d6f40f6226ad`… |
| p3_off | off | timed | 7 | 0/0 | 21857 | 4.773 | 4658.379 | 188.165 | 187.714 | 1402.543 | `0ee0d6f40f6226ad`… |
| p3_on | tileir | timed | 8 | 0/0 | 22699 | 4.807 | 4706.161 | 187.580 | 187.022 | 1419.114 | `0ee0d6f40f6226ad`… |

### 4.2 每 run TIMING phases（ms，完整 17 项）

| run | plan_parse | alloc | alloc_init | input_load | module_load | build | inspect | instantiate |
|---|---|---|---|---|---|---|---|---|
| warm_off | 496.555 | 400.536 | 68.493 | 89.292 | 2.560 | 119.956 | 0.020 | 578.277 |
| warm_on | 649.257 | 507.963 | 94.803 | 115.499 | 2.196 | 95.237 | 0.013 | 754.765 |
| p1_off | 372.631 | 294.791 | 49.833 | 88.495 | 1.557 | 106.876 | 0.021 | 753.735 |
| p1_on | 645.890 | 507.610 | 93.480 | 116.796 | 2.797 | 107.645 | 0.022 | 736.849 |
| p2_on | 654.062 | 512.025 | 96.898 | 114.734 | 3.277 | 101.536 | 0.037 | 754.908 |
| p2_off | 647.836 | 513.841 | 93.820 | 113.922 | 2.358 | 92.834 | 0.012 | 754.302 |
| p3_off | 663.356 | 519.611 | 95.174 | 116.820 | 2.381 | 112.339 | 0.034 | 725.222 |
| p3_on | 658.149 | 517.718 | 94.283 | 114.105 | 2.565 | 99.080 | 0.038 | 766.213 |

| run | launch | stream_sync | device_sync | post_fnv | write | graph_destroy | buffer_free | mod_unload |
|---|---|---|---|---|---|---|---|---|
| warm_off | 0.837 | 183.597 | 1.329 | 1426.353 | 0.117 | 1272.624 | 144.116 | 0.152 |
| warm_on | 0.575 | 186.386 | 0.344 | 1492.904 | 0.247 | 1270.793 | 146.141 | 0.100 |
| p1_off | 0.511 | 187.110 | 1.080 | 960.718 | 0.108 | 1222.007 | 98.093 | 0.201 |
| p1_on | 0.684 | 186.750 | 0.757 | 757.649 | 0.098 | 1236.232 | 97.754 | 0.061 |
| p2_on | 0.579 | 186.050 | 0.253 | 1459.996 | 0.275 | 1279.021 | 152.347 | 0.213 |
| p2_off | 0.545 | 186.431 | 0.531 | 1488.296 | 0.233 | 1270.399 | 144.801 | 0.090 |
| p3_off | 0.451 | 187.153 | 0.561 | 1447.484 | 0.276 | 1252.417 | 150.028 | 0.099 |
| p3_on | 0.558 | 186.702 | 0.320 | 1459.455 | 0.308 | 1277.483 | 141.534 | 0.097 |

### 4.3 汇总统计（timed n=3；median / min / max）

单元：`host_wall_ms`、`compile_ms`、`local_interpret_ms` 为 ms；`device_elapsed_s` 为 s；其余为 ms。完整指标（含未列出的 phase）在 `reports/r1c_stats.json`。

| 指标 | off（中位/最小/最大） | tileir（中位/最小/最大） | 中位差（on−off） | 差% | 比值（on/off） |
|---|---|---|---|---|---|
| total_ms | 4658.379 / 3793.528 / 4702.063 | 4705.603 / 3889.237 / 4706.161 | +47.224 | +1.01% | 1.0101 |
| launch_sync_ms | 188.165 / 187.507 / 188.700 | 187.580 / 186.883 / 188.191 | −0.585 | −0.31% | 0.9969 |
| sync_ms | 187.714 / 186.963 / 188.189 | 187.022 / 186.303 / 187.507 | −0.692 | −0.37% | 0.9963 |
| teardown_ms | 1402.543 / 1320.301 / 1415.291 | 1419.114 / 1334.047 / 1431.581 | +16.571 | +1.18% | 1.0118 |
| host_wall_ms | 20792 / 20572 / 21857 | 21937 / 21851 / 22699 | +1145 | +5.51% | 1.0551 |
| compile_ms | 977.060 / 961.540 / 989.640 | 1015.950 / 1011.530 / 1038.110 | +38.890 | +3.98% | 1.0398 |
| local_interpret_ms | 1723.971 / 1211.927 / 1744.292 | 1957.023 / 1604.417 / 2205.839 | +233.052 | +13.52% | 1.1352 |
| device_elapsed_s | 4.773 / 3.911 / 4.810 | 4.807 / 4.001 / 4.826 | +0.034 | +0.71% | 1.0071 |
| plan_parse_ms | 647.836 / 372.631 / 663.356 | 654.062 / 645.890 / 658.149 | +6.226 | +0.96% | 1.0096 |
| alloc_ms | 513.841 / 294.791 / 519.611 | 512.025 / 507.610 / 517.718 | −1.816 | −0.35% | 0.9965 |
| instantiate_ms | 753.735 / 725.222 / 754.302 | 754.908 / 736.849 / 766.213 | +1.173 | +0.16% | 1.0016 |
| launch_ms | 0.511 / 0.451 / 0.545 | 0.579 / 0.558 / 0.684 | +0.068 | +13.31% | 1.1331 |
| stream_sync_ms | 187.110 / 186.431 / 187.153 | 186.702 / 186.050 / 186.750 | −0.408 | −0.22% | 0.9978 |
| post_fnv_ms | 1447.484 / 960.718 / 1488.296 | 1459.455 / 757.649 / 1459.996 | +11.971 | +0.83% | 1.0083 |
| graph_destroy_ms | 1252.417 / 1222.007 / 1270.399 | 1277.483 / 1236.232 / 1279.021 | +25.066 | +2.00% | 1.0200 |
| buffer_free_ms | 144.801 / 98.093 / 150.028 | 141.534 / 97.754 / 152.347 | −3.267 | −2.26% | 0.9774 |

- 配对差值（base=off、opt=tileir；pair2 实际执行顺序为 on 先、off 后）：pair1 `p1_off→p1_on` +95.709 ms / +2.52%（1.0252×）；pair2 `p2_off→p2_on` +3.540 ms / +0.075%（1.0008×）；pair3 `p3_off→p3_on` +47.782 ms / +1.03%（1.0103×）。
- `perf_ab` 工具：对 3 对各生成 `reports/perf_ab/pair{1,2,3}.json`（8 项 comparison 指标、metadata 透传、无阈值时 `verdict.status=not_evaluated`、`gate_evaluated=false`）；**未传阈值，不据此宣称 PASS**。工具按单 pair 单条 TIMING 解析；n=3 汇总采用本目录的 `r1c_stats.json`。

### 4.4 精度与输出一致性

- 8 次设备 run 全部 `status=pass`、`e2e_rc=0`、`device_rc=0`、`device_ok=True`、`compare.pass=True`；设备侧 `max_abs=0.0004986226558685303`、`max_ulp=6`、`fail_count=0`、nan/inf/nonfinite 不匹配均为 0。两臂误差值相同。
- 8 次输出均为 `prob_1`：6112 B（payload 2000 B），sha256 全部为 `0ee0d6f40f6226adf498fbda93385e5770857f420897047dd417a39cc5b8c8f5`。
- 各臂所有 run 的 plan sha256 分别稳定为 off `0fd768a7…` / tileir `b89729e8…`；tileir 每次均 57 ops / 0 fallback / tile ELF sha `7bbb9027…`。

## 5. 协议有效性分析

- **主机侧有效**：tileir 臂不是回退——`tileir_ops=57`、`tileir_fallback=0`、生成 `tile_c28ec5ad19bc.elf` 且 plan 与 off 不同；两臂 guard PASS、missing=[]、本地 golden 误差 PASS，plan/ELF hash 稳定可复现。
- **设备侧有效**：8/8 次完成（含首次 tileir on），无超时、无异常输出、无健康/root/boot_id 异常，未发生重启；两臂输出逐位同 sha 且误差门通过；TIMING/device.log 与 e2e report 正常落盘。
- **计时解释受限**：n=3 对 timed，tileir 中位 total 比 off 高 47.224 ms（+1.01%），但两臂的最小/最大值区间重叠，且首对 `p1` 两臂均比后续低约 800 ms（噪声/状态波动）；`launch_sync`/`sync` 反而低约 0.6 ms；差值与范围同量级，**不能判定 tileir 退化或提升**。host wall 的 +5.5% 主要来自每 run 重新编译/本地 interpret 波动，非纯设备指标；`perf_ab` 不评估门禁。
- `perf_ab` 的 `metadata` 记录了 arm、pair/order、plan/ELF/output/input sha、health 与 cold/warm（timed 均在 warmup 之后）；工具 limitations 中“e2e 不透传 timing”是旧文案，本窗口实际使用 Q25 的 `--runner-timing` 透传。

## 6. 与 Q31 主机数据对照

- 与 Q31 表一致：两臂 plan_sha256、plan_bytes、nodes、tileir_ops/nodes/fallback、tile_ops、tile_elf 名称/字节数/前缀、model/golden/input sha、guard 的 missing=[] 与 warnings=1（off waived 1974、tileir waived 2524）。
- 有差异但不改变结论：Q31 的 off 臂 guard 记录 `elfs resolved=16`，本轮为 15（两轮 plan 相同、missing=[]）；未进一步追查该计数差异。主机 compile_ms/interpret_ms 与 Q31 不同（Q31 off/tileir 963.4/1044.8 ms、1196.051/1253.966 ms；本轮 1104.24/1006.57 ms、1508.931/1750.782 ms），属主机负载/环境差异，仅作参考，不用于设备性能结论。
- Q31 当时 e2e 尚未透传 `--runner-timing`；本轮按 Q25 后能力经 e2e 执行并在 device.log/TIMING 中拿到真实设备数据。

## 7. 健康、清理与证据

- 前后健康：boot_id 始终 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；结束后 uptime 930089.05 s，`su -c id` 仍为 uid=0(root)；清理前后 `ps` 无 `xmnpu_kgraph_run` 残留；每次 run 后健康检查均正常。
- 清理：远端专用根 `/data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_googlenet_r1`（清理前含 8 个 run 子目录）已在持锁下 `rm -rf` 并复核不存在；设备 `/tmp/*googlenet*` 无残留；`.devlock` 保留（mode=666, root:root, size=0）；未写/改系统分区或库、未写频/热节点、未重启。主仓 R1c runner sha 未变（`e3fd69a2…`）；worktree 临时 symlink 已清理，工作区提交后干净。
- 证据（ignored，未提交）：`artifacts/xmnpu/perf_ab_googlenet/`，3185 个文件、约 989 MB；清单 `EVIDENCE_SHA256SUMS.txt`（3185 行、sha256 `5baa003557bdc17ad299433484a2db5efc3846b4ffdc18f877468b1d249b38d5`）。关键文件：`reports/host_{off,tileir}/m1_googlenet.json`；`reports/r1c_<run>/m1_googlenet.json`（8）；`runs/r1c_<run>/googlenet/device/device.log`（8，含完整设备命令与 TIMING）；`reports/r1c_runs.json`、`r1c_stats.json`、`r1c_summary_table.txt`、`host_compare_summary.json`；`reports/perf_ab/pair{1,2,3}.json`；`logs/health_pre.txt`、`health_after_*.txt`、`health_post_cleanup.txt`、`run_device_window.sh`。

## 8. 限制与下一步建议

- 限制：仅 googlenet f16、单窗、n=3 对 timed（加 2 warmup）；未控频/热，环境为 ambient；仅比较 tileir off/on，未对比手写 FSR4/ORT GPU/xnnl；未启用 reuse/frames/quiet/异步流水；主机与设备时间不可混算；**不能据此宣称验收 3 完成、性能无退化或 tileir 加速**。
- 证据体量：证据目录约 989 MB（主要为每次 run 保留的 `ir_v2.json`/staging/device 目录）；按 lead 要求全部保留在 ignored artifacts，可由 lead 决定是否后续裁剪。
- 下一步（均待 lead 另行批准，本任务未执行）：优先考虑 densenet121 f16 `tileir off vs on` 单窗以检验更高 tileir 覆盖；后续窗口可在协议允许范围内评估固定频点/热控与更多配对；googletest/tileir 另行批准。任何新窗口仍应先主机校验 `tileir_fallback=0`、tile_elf 非空、guard/local PASS，再按 `.devlock`+timeout+fail-stop 执行。
