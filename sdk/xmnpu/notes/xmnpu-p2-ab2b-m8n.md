# P2-AB2b-M8N：8 个 dispatch=1 节点共享同一 B box8（离线实现）

日期：2026-12-29（主仓外 worktree `ds_ab2b_m8n`，分支 `ds/p2-ab2b-m8n`，基线 `cf7dcee`）
状态：**离线实现、静态验证与唯一真机单窗通过（1× PASS，16384/16384 bit-exact）**。设计依据：beam
`3e98a02` 的 8 节点共享 B 稳妥方案（`.worktrees/beam_ab2b_m8k8_design/notes/xmnpu-p2-ab2b-m8k8-design.md`）。

## 1. 目标与方案

用**全部已验证字段**得到 M=8、K=8 的完整 8 行 C（16384 B = 8×512 f32），绕过尚未解码的 3-desc
C box8/f10：

- 8 个节点 `n0..n7` 共用同一个 ELF（192 词 K=8 静态展开，无 FMA；f00/f10/window 不猜、不改旧合同）。
- 节点 d：A subbuf `a<d> = ab+d*2048`，C subbuf `c<d> = c+d*2048`，B subbuf 共享 `b = ab+16384`。
- A/C：3-desc box1，P1 `512,1,1` / P2 `512,8,1,1` / P3 `512,1,1,1`；B：box8，P1 `512,8,1` /
  P2 `512,8,1,1` / P3 `512,8,1,1`，box=0x4000，窗口 `0x8000..0xC000`（A/C 窗口 `0..0x800`、`0x4000..0x4800`）。
- 每节点 `dispatch=1`、`block=512`、`grid=1`、`traversal=0`、`shared=0x20000`，6 个参数：
  `tma:a<d>:3:0:...`、`tma:b:3:1:...`、`tma:c<d>:3:2:...`、`u32:0`×3。
- `ab` 32768 B（A 8×512 f32 占 0..16384，B 8×512 f32 占 16384..32768），`c` 16384 B。
- 输入 A：`A[d,k]=2^(d+k)`（d,k<8），其余 lane 为 +0.0；每行可区分，可查行置换/缺行。
  B：`B0` 用固定 seed 20261230 + AB2 边缘 lane，`B[k,i]=(k+1)*B0[i]`（lane511=1e20）。
- oracle（独立逐步 f32，顺序固定，无 FMA）：

  ```
  for d=0..7, i=0..511:
      acc = +0.0f
      for k=0..7:
          prod = rn_f32(A[d,k] * B[k,i])
          acc  = rn_f32(acc + prod)
      C[d,i] = acc
  ```

验证了 `C` 与 f64 单次舍入矩阵乘在至少一个 lane 上不同（两步舍入被 oracle 固定），且 k 逆序累加
在部分 lane 不同（顺序固定）。8 行两两不等。

## 2. 实现文件

- `tools/xmnpu_p2_tma_probe_m8n.py`：生成器/检查器（`--emit`、`--check`、`--out-dir`、`--dry-run`；
  产物含 ELF/plan/input/expected/meta.json/SHA256SUMS）。192 词内核体与 AB2b-B8 逐词相同，仅 kernel/module
  名改为 `ProbeAb2bM8K8N512F32`。
- `tools/xmnpu_p2_tma_probe_m8n_run.py`：主机侧 runner 脚本（`--check` 预检、`--dry-run` 打印命令与
  evidence 路径，**不调用 adb/su**；真机逻辑沿用 AB2b-B8 runner 框架，待单窗批准后使用）。
- `tools/xmnpu_guard.py`：新增独立 M8N 合同与校验（旧 AB2a/AB2b-B8/Probe-A 合同、SHA、waiver 规则不变）：
  - 常量：`AB2B_M8N_CONTRACT=tma_probe_ab2b_m8k8_f32`、`AB2B_M8N_PLAN_CONTRACT=tma_probe_ab2b_m8k8_f32_plan`。
  - `_tp_check_gemm_ab2b_m8n`（复用 B8 词表/几何检查）、`_tma_ab2b_m8n_plan_node_check`（27 行 plan 精确
    文本 + 8 节点几何/args/launch/共享 B）。
  - 新非豁免错误码：`PLAN_AB2B_M8N_SHA/ELF_SHA/ARGS/TMA/U32/BUFFER/LAUNCH/LAYOUT`。
  - 新增 `REVIEWED_P1_ELF_SHA256` 条目（waiver 仍为 18 条：ISA_CTRL×2 + ISA_SYNC×16）、
    `TEMPLATE_ELF_CONTRACTS`/`TEMPLATE_CONTRACTS` 注册、`_tp_run_contract` 分支、plan marker 与节点分发。
- `tools/test_xmnpu_p2_tma_probe_m8n.py`：15 个离线单测。

未修改：`tools/xmnpu_p2_tma_probe_ab2b.py`、`tools/xmnpu_p2_tma_probe_ab2b_run.py`、`tools/xmnpu_p2_gemm_ab2.py`、
`tools/npu/src/xmnpu_kgraph_run.cpp`、其它 notes/SDK。

## 3. Runner/plan 兼容性确认

`tools/npu/src/xmnpu_kgraph_run.cpp` 的 plan 解析支持任意多节点（`node` 行）、`subbuf` 任意偏移/长度
别名视图（`subbuf: offset beyond parent` / `size beyond parent` 检查），节点可在共享只读 subbuf（B）上
各自持有私有 A/C subbuf；输出 `c` 为 16384 B。runner 脚本按整个 `c` 缓冲回写并比较 16384 B；
未修改 runner 源码。

注意：8 个节点无 deps，运行期节点调度顺序/并发不由 plan 强制；每节点私有 VMEM，B 只读共享，A/C
互不重叠，结果不依赖执行顺序（oracle 为逐行独立计算）。

## 4. 合同与产物 SHA

| 项 | 值 |
| --- | --- |
| ELF | `probe_ProbeAb2bM8K8N512F32_fa430f5545.elf`，3160 B，sha256 `fa430f55455a38d7edcec9c1e3f64982593b36ff13f710eeb6b13f945ea5ceda` |
| plan | `tma_ab2b_m8n_m8k8n512.xkg`，3607 B，sha256 `4293a6750d4421b7ee368d6cf87bf7e2bea829434bb46cbac8461d93f8c41ff5` |
| input | 32768 B，sha256 `b762a11cd095b10cbd441e01152cf7637fc858eedb95291306d4f2d5f5212a3b` |
| expected | 16384 B，sha256 `6a421aa867a253e59a2b82d7ad8e97a5f8501a5304f6d1ab547049703e382b19` |
| meta.json | 11656 B，sha256 `3a8f870fe58296fd9c1f414c20b7153b3460e97c81b918e69c193812d97cddef` |
| SHA256SUMS | 475 B，sha256 `8ac1242ba949c2cbded741947b1fbe0dab1d37f8e25d4ab58af2b1cf585a265d` |

合同：`tma_probe_ab2b_m8k8_f32`（ELF）/ `tma_probe_ab2b_m8k8_f32_plan`（plan）；contract marker `P2-AB2b-M8N`；
`device_verified=false`。

## 5. 验证证据（主机/离线）

```bash
cd ".worktrees/ds_ab2b_m8n"
PY="/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python"

# 生成 + 确定性检查（含 strict PASS waived=18 与 --no-waiver FAIL 18）
$PY tools/xmnpu_p2_tma_probe_m8n.py --emit --out-dir artifacts/xmnpu/p2gemm_static/ab2b_m8n
$PY tools/xmnpu_p2_tma_probe_m8n.py --check --out-dir artifacts/xmnpu/p2gemm_static/ab2b_m8n

# 新单测
$PY -m unittest -v tools/test_xmnpu_p2_tma_probe_m8n.py            # 15/15 OK

# 旧合同回归
$PY -m unittest tools/test_xmnpu_p2_tma_probe_ab2b.py              # 17/17 OK
$PY -m unittest tools/test_xmnpu_p2_tma_probe_a.py                 # 17/17 OK
$PY -m unittest tools/test_xmnpu_guard.py                          # 214/214 OK（需主仓 artifacts fixtures）

# runner 主机侧
$PY tools/xmnpu_p2_tma_probe_m8n_run.py --check --art-dir artifacts/xmnpu/p2gemm_static/ab2b_m8n
$PY tools/xmnpu_p2_tma_probe_m8n_run.py --dry-run --art-dir artifacts/xmnpu/p2gemm_static/ab2b_m8n --timestamp 20261229_010000
```

期望输出摘要：

- `AB2bM8N CHECK: OK`；guard `PASS (strict=True errors=0 warnings=0 infos=0 waived=18)`，
  contract=`tma_probe_ab2b_m8k8_f32_plan`；`--no-waiver FAIL 18 as designed (waived=0; policy-only d4c/06 x2 + d60 x16)`。
- 新单测覆盖：几何/plan 精确文本与负向扰动、输入布局、独立标量 oracle、行可区分、无 FMA、逆序差异、
  192 词与 B8 逐词一致、词级篡改拒绝、guard 注册与 strict/no-waiver、plan 负向错误码（layout/tma/u32/
  buffer/launch/args/SHA）、ELF 替换拒绝、产物确定性与篡改检测、CLI emit/check、runner `--check/--dry-run`
  不调 adb 与篡改拒绝。
- `--dry-run` 输出 `AB2b-M8N DRY-RUN ... no adb/su invoked`，`out[0:16384]`，evidence 名前缀
  `p2gemm_tma_probe_ab2b_m8n_<timestamp>`。

worktree 默认缺 ignored fixtures（`artifacts/` 未入库）；本次以“真实目录 + 文件级只读 symlink”镜像主仓
`artifacts/` 运行 `test_xmnpu_guard.py`，结束后已清理（不提交）。

## 6. 风险/未验证点

1. B d2000f01 窗口立即数语义为推断（窗口 0x2000→0x8000 搬运是待测假设），非字段解码。
2. B box rows=8 + P2/P3 tensor rows=8 + dispatch=1 是未验证的硬件组合（设计目标即探测该组合）。
3. A[d,k] 在字节偏移 4k 的 T=9 标量 load 仅在本族 AB2a 的 offset 0 验证过（K=8 标量偏移是新的）。
4. 8 节点共享只读 B，无 deps；运行期调度顺序/并发不由 runner 强制（结果按行独立，理论上顺序无关）。
5. guard 新错误码均非豁免；`--no-waiver` 失败是设计预期（18 条政策 findings），不是缺陷。
6. 本阶段未上设备，无真机输出/误差数据；真机单窗需 lead+用户批准，后续按 AGENTS.md 持锁/超时/单次最小执行。

## 7. 真机唯一单窗结果（2026-12-29 00:39:25–00:39:26）

- 命令（工作树 HEAD `283e60f`，lead 批准）：
  `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_m8n_run.py --run --confirm-window --timestamp 20261229_004200`
- 结果：`SINGLE-WINDOW TMA PROBE-AB2b-M8N: PASS`，exit 0，attempts=1，retry=false，variant_switch=false。
- 输出：`out.bin` 16384 B，sha256 `6a421aa867a253e59a2b82d7ad8e97a5f8501a5304f6d1ab547049703e382b19`，与
  expected 完全一致；`out[0:16384]` 全范围 **16384/16384 bit-exact**（`undefined_rows=[]`）。
- 耗时：runner `rc=0 elapsed_s=0.124`；graph instantiate 1.324 ms；`LaunchGraphAsync/StreamSync/DeviceSync`
  全部 0，graph launch avg 1.144 ms（8 节点 1 iter）。
- 健康：health_before/after 均 `ok=true`；boot_id 前后均为
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a`（未变）；root `uid=0(root) context=u:r:ksu:s0`；`problems=[]`，
  `transition_problems=[]`。设备 runner 二进制 sha256 经 lead 锁内核对为
  `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`。
- 远端：`/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_m8n_20261229_004200`；cleanup
  `rm -rf` 执行 `ok=true rc=0`（`cleanup.skipped=false`）。
- 证据目录（ignored，保留供 lead 复制入 main）：
  `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_m8n_20261229_004200/`，含 `result.json`、
  `out.bin`、`runner.txt`、`health_before.json`、`health_after.json`、`guard_summary.txt`、
  `run_tma_probe_ab2b_m8n.sh`、`sha256sums.txt`（成功路径不写 `FROZEN.json`；该文件仅失败时生成）。
  注意 `guard_summary.txt` 的 reviewed 文案仍含旧 “device NOT RUN”，但 ELF/plan 合同 SHA 未变；
  结果以 `result.json` 为准。
- 结论：8 节点共享 B box8（`ab+16384`）、A/C `ab+d*2048`/`c+d*2048`、B 窗口 `0x8000..0xC000`、
  K=8 静态展开在本次几何下全部按 oracle 逐位出结果；D2000F01/B box8/标量偏移假设得到一次性验证。

## 8. 后续

单窗已用完，**未重试、未切换变体**。evidence 与 artifacts 保留在 worktree 的 ignored 目录，
等待 lead 复制/整合入 main；旧合同与 guard 规则未变，不新增 waiver.

> 证据路径说明（R118 集成核对）：本次单窗 result.json 内 `evidence_dir` 为执行时 worktree 路径（`.../.worktrees/ds_ab2b_m8n/artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_m8n_20261229_004200`），不改写历史字段；主仓副本位于 `artifacts/xmnpu/qa/ab2b_m8n_evidence_20261229_004200/`，产物位于 `artifacts/xmnpu/p2gemm_static/ab2b_m8n/`。

## 9. R145 生产化集成（host-only；2026-12-29）

- 集成：Q123/Q124/Q125/Q126 设计/复核/合同/验收笔记 + beam M8N opt-in 生产化实现（`gemm_f32_m8k8_ab2b`，`--gemm-backend ab2b-m8n`；默认 conv/Route A 不变，不自动路由/不静默回退）已按批次落入本 worktree；Q127 仅应用 guard 纯注释/状态文案修正（不改 guard 逻辑/waiver/合同/阈值）。
- 证据（冻结，逐位迁移，不触设备/不新增设备窗）：`artifacts/xmnpu/qa/ab2b_m8n_evidence_20261229_004200/`（8 文件；`result.json` 为准，`guard_summary.txt` dc49b303… 为旧文案留存）；产物 `artifacts/xmnpu/p2gemm_static/ab2b_m8n/`。plan `4293a675…` / ELF `fa430f55…` / expected `6a421aa8…` / token `probe_ProbeAb2bM8K8N512F32_fa430f5545.elf`。
- guard：strict waived=18（`ISA_CTRL_UNVERIFIED x2 + ISA_SYNC_UNVERIFIED x16`）/ `--no-waiver` FAIL 18；合同/waiver/证据 `guard_summary.txt` 未改。
- 限制：固定 shape M=8,K=8,N=512 f32 单 MatMul/Gemm、B 常量、无 batch/转置/bias/激活；仅 host-only 验证（未触设备/未 push）；不声称 AB2b 完整/M2 达成/生产默认；用户待决 8 项仍未决。
