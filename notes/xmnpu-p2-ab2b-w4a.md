# P2-AB2b-W4a（dispatch=8、K=1、B box8）实现与设备单窗验证笔记

日期：2026-12-29（主机离线实现；lead 批准后设备唯一单窗 **PASS**，见 §10）
分支：`ds/p2-ab2b-w4a`
设计输入：`beam/p2-ab2b-w4a-design` @`9805ad4`（`notes/xmnpu-p2-ab2b-w4a-design.md`）
前置审计：`qwen/p2-ab2b-w4a-prereq` @`d617f5b`（`notes/xmnpu-p2-ab2b-w4a-prerequisites.md`）

## 1. 范围

- 主机离线实现：生成器/emit/check/plan/meta/expected、runner（`--check`/
  `--dry-run`/`--run`，单窗纪律）、guard 最小 hunk、单测与笔记。
- 离线阶段**不触设备**；其后经 lead 明确批准（Q53 审计 + 03:05:41 锁内
  复检），仅执行一次设备单窗 `--run --confirm-window`（见 §10）。
- 全程未 push，未改主仓/main，未重试、未切变体、未执行第二次。
- 几何与 W2/W3 相同，唯一差异是 `dispatch=8`；ELF 逐字节复用 W2，input 与 W3
  相同，expected 从 W3 的 4096 B（2 行）扩展为 16384 B（全 8 行）。

## 2. 合同与几何

| 项 | 值 |
|---|---|
| 模板合同 | `tma_probe_ab2b_w4a_f32` |
| plan 合同 | `tma_probe_ab2b_w4a_f32_plan` |
| marker | `P2-AB2b-W4a` |
| kernel | `ProbeAb2bW2D2K1N512F32`（W2 128 词） |
| ELF | `probe_ProbeAb2bW2D2K1N512F32_1b34824c65.elf`，2656 B，sha256 `1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b`（= W2） |
| A | box1/tensor8，f00=`0x1b010`，窗 `[0x0000,0x0800)`，16384 B |
| B | box8/tensor8，f00=`0x10`，窗 `[0x8000,0xC000)`，box 0x4000 B，16384 B |
| C | box1/tensor8，f10=`0x1006`，窗 `[0x4000,0x4800)`，16384 B |
| shared | `0x20000` |
| plan | `buf ab 32768` + `subbuf a 0 16384` + `subbuf b 16384 16384` + `buf c 16384`；`block=512 dispatch=8 traversal=0 shared=0x20000`；K=1 单轮，128 词，3 TMA + 3 个 `u32:0` |
| input | 32768 B，sha256 `379fd6984b1cd456082b03f483d5bb79c3cc880b9c11b74d3187ccb4de8db27c`（与 W3 相同） |
| expected | 16384 B，sha256 `66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2` |
| plan 文件 | `tma_ab2b_w4a_d8k1n512.xkg`，961 B，sha256 `c1a9897517c63a294377ad9fcf6ebb851a519d9256f87840a5c61a425f46dfb9` |
| meta.json | 19287 B，sha256 `3d7a8973ae4db770159d9dc0d382c22459e5b6c6d9116835bf76e1ce82835d43` |
| SHA256SUMS | 477 B，sha256 `f462add70b102c1dfb7b7513fe9106500ed0d6f4294fb83202d41971e677d0be` |

计划 10 行（5 行注释 + 4 行 buffer 布局 + 1 行 node）。注释不包含
`P2-AB2b-W2`/`P2-AB2b-W3` 标记。W4a 的 ELF SHA 与 W2 共享，因此
`TEMPLATE_ELF_CONTRACTS` 映射仍唯一归属 W2；W4a 由 `plan_sha` + marker
区分，是独立的 plan 合同。

## 3. 期望 H1 矩阵（全 8 行）

对每个 d=0..7：`A[d,0]=2^(d+1)`，`B[d,0]=1.0`，`B[d,1]=d+2`，其余 lane 为
`+0.0f`；`C[d,i]=rn_f32(+0.0f + rn_f32(A[d,0]*B[d,i]))`（先 MUL 后 ADD，
两次舍入，无 FMA，无 f64 累加）。因此：

- `lane0 = L = 2^(d+1)`，读出 A 实际使用的行；
- `lane1 = 2^(d+1)*(d+2)`，`R = lane1/lane0 = d+2` 读出 B 实际使用的行；
- 其余 510 lane 为 `+0.0f`。

| d | lane0 (L) | lane1 | (L,R) | 分类 |
|---|---|---|---|---|
| 0 | 2 | 4 | (2, 2) | `h1_row_0` |
| 1 | 4 | 12 | (4, 3) | `h1_row_1` |
| 2 | 8 | 32 | (8, 4) | `h1_row_2` |
| 3 | 16 | 80 | (16, 5) | `h1_row_3` |
| 4 | 32 | 192 | (32, 6) | `h1_row_4` |
| 5 | 64 | 448 | (64, 7) | `h1_row_5` |
| 6 | 128 | 1024 | (128, 8) | `h1_row_6` |
| 7 | 256 | 2304 | (256, 9) | `h1_row_7` |

分类集合：`h1_exact, row_mismatch, garbage_or_nan, zero_row, missing_row,
short_output, oob_hang`。设计矩阵：
- 全 8 行逐位等于 H1 → `h1_exact`（H1 确认，d=7 不 fault）；
- 某行 lane0 != 2^(d+1) 或行缺失/短输出 → `row_mismatch`/`missing_row`/
  `short_output`（A offset != d 或 C 写跳过，fail-stop）；
- 某行 R != d+2 → `row_mismatch`（B offset != d，fail-stop）；
- 行 1..7 全零而 row0 持有 block7 值 → `zero_row`（C 未按 block 偏移，fail-stop）；
- NaN/inf/垃圾 → `garbage_or_nan`（OOB/非法读，fail-stop FROZEN）；
- 挂死/超时/runner 失败/输出不足 → `oob_hang`（fail-stop FROZEN，无重试）。

`undefined_rows = []`（全 8 行都有 oracle，不再有未定义行）。

## 4. guard 最小 hunk（`tools/xmnpu_guard.py`）

- `NONWAIVABLE_CODES` 新增 8 个不可豁免码：
  `PLAN_AB2B_W4A_{SHA,ELF_SHA,ARGS,TMA,U32,BUFFER,LAUNCH,LAYOUT}`
  （`tools/xmnpu_guard.py:1816` 起）。
- `TEMPLATE_CONTRACTS` 注册 `tma_probe_ab2b_w4a_f32`
  （`tools/xmnpu_guard.py:4671`）；说明 W4a 复用 W2 ELF、只改 plan
  header/marker 与 dispatch=8；设备 NOT RUN。
- 新增 `AB2B_W4A_*` 常量（`tools/xmnpu_guard.py:8234` 起）：合同名、marker、
  共享 W2 ELF SHA、plan SHA `c1a98975…`、几何/窗口/args/launch（dispatch=8）。
- `_tp_run_contract` 中 `AB2B_W4A_CONTRACT` 走 `_tp_check_gemm_ab2b_w2`
  （同一内核词汇表，仅 plan 不同）。
- 新增 `_tma_ab2b_w4a_plan_node_check`（`tools/xmnpu_guard.py:12604`）：
  独立 W4a plan 结构门，硬码 `PLAN_AB2B_W4A_*`；检查 6 args、3 个 TMA
  descriptor（gid 0/1/2）、A/C box 512x1/tensor8、B box/tensor8、B window
  `[0x8000,0xC000)` 且不与 C `[0x4000,0x4800)`/A `[0x0,0x800)` 重叠、低于
  shared 0x20000、buffer 大小（ab>=32768，c>=16384，均>=16384）、
  launch `block=[512,1,1] dispatch=[8,1,1] grid=[1,1,1] traversal=0
  shared=0x20000`，以及 5 条 reviewed 语义行逐行匹配。
- marker + 精确 plan SHA 门：含 `P2-AB2b-W4a` 而 SHA 不等于固定值 →
  `PLAN_AB2B_W4A_SHA`（`tools/xmnpu_guard.py:13219`）。
- 路由（`tools/xmnpu_guard.py:14060` 起）：`ab2b_w4a_marked` 优先，W3/W2/
  AB2A 分支显式排除 W4a；W4a 节点先查 kernel/ELF token/精确 ELF SHA
  （`PLAN_AB2B_W4A_ELF_SHA`），再进结构门。
- 共享 W2 ELF 的既有 2×`ISA_CTRL_UNVERIFIED` + 9×`ISA_SYNC_UNVERIFIED`
  策略发现仍由既有精确 SHA 的 W2 P1 waiver 覆盖：`waived=11`；
  `--no-waiver` 仍 `FAIL errors=11`。旧 AB2a/Probe-A/B8/M8N/W2/W3 合同与
  waiver 数零改动。

## 5. runner（`tools/xmnpu_p2_tma_probe_w4a_run.py`）

- 模式：`--check`（主机 pins/recipe/guard 预检，不触 adb）、`--dry-run`
  （打印精确计划窗口，不调用 adb/su）、`--run --confirm-window`（唯一可执行
  单窗入口）。无 `--confirm-window` 时 `--run` 以 rc=3 拒绝；多模式 rc=2。
- `--timestamp` 必须为 `YYYYMMDD_HHMMSS`；evidence 目录已存在时拒绝；
  远端用 `mkdir`（非 `-p`）创建唯一时间戳目录，已存在则失败且**不**清理该目录
  （只有 mkdir 成功后才置 `cleanup_needed`，避免误删他轮目录）。
- 先做 guard strict preflight + `--no-waiver` 负向检查（必须仍 FAIL 11），
  预检失败在触 adb 前拒绝。
- boot_id 钉扎 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`：`health_before`
  校验（`SD.device_health` 内置钉扎），并在运行后 `health_after` +
  `_check_transition`（boot_id 变化/uptime 回退/root 丢失均失败）。
- 远端 run script 在设备锁内：
  - `exec 0< /data/local/tmp/fsr4_npu/.devlock || exit 91`
  - `flock -x 0 || exit 92`
  - 进入本轮时间戳目录，检查 `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run`
    （脚本用 `../xmnpu_kgraph_run`），**在锁内**用 `sha256sum` 计算并比对
    钉扎值 `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`；
    缺失（exit 94）/不符（exit 95）直接 fail-closed，不是只记录。
  - 仅在锁与 SHA 门通过后 `timeout 30` 执行一次，`RUNNER_RC=$rc`。
- 单窗纪律：`attempts=1`、`retry=false`、`variant_switch=false`；唯一窗口。
- 拉取 out.bin，`out[0:16384]` 全 8 行逐字节比较；`out_sha256` 为比较段
  SHA，`out_full_sha256` 为整文件 SHA；`output_size_ok` 要求 16384 B。
- 分类：`classify_output` 逐行给出 `(L,R)`、`observed_h1_pair`、NaN/inf/
  zero 计数、期望匹配与行分类；NaN/垃圾/零行/缺行/短输出/挂死/超时/
  runner 失败均 `match=false`、fail-closed 写 `FROZEN.json`，无重试。
- 证据目录
  `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w4a_<ts>/`：
  `result.json`、`out.bin`、`runner.txt`、`health_before.json`、
  `health_after.json`、`guard_summary.txt`、`sha256sums.txt`、run script，
  失败时 `FROZEN.json`。
- 清理：`finally` 中仅 `rm -rf` 本轮时间戳目录，并在执行前校验路径前缀为
  `/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_w4a_`；异常即停
  FROZEN，无重试。

## 6. 测试与证据（主机离线，2026-12-29）

| 项 | 命令 | 结果 |
|---|---|---|
| W4a 单测 | `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w4a.py` | **34/34 PASS** |
| guard 单测 | `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` | **214/214 PASS** |
| W2 回归 | `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w2.py` | **18/18 PASS** |
| W3 回归 | `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w3.py` | **30/30 PASS** |
| QA | `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` | **26/26 PASS**（使用只读 symlink 补齐 ignored 夹具；见 §7） |
| 生成器 emit | `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4a.py --emit` | 两次逐字节一致；5 文件 |
| 生成器 check | `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4a.py --check` | strict PASS `errors=0 waived=11`；内部负向 `--no-waiver` 得 `errors=11` |
| runner | `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4a_run.py --check` | `TMA PROBE-AB2b-W4a RUN PRECHECK: PASS`（strict PASS；no-waiver FAIL 11） |
| runner dry-run | `..._run.py --dry-run --timestamp 20261229_120000` | PASS；无 adb/su、无 evidence 目录 |
| runner 拒绝 | `..._run.py --run`（无 `--confirm-window`） | rc=3，`REFUSED: --run requires --confirm-window` |

注：生成器 `--check` 内部已经跑 `--no-waiver` 负向检查并打印
`AB2bW4a GUARD: PASS (strict precheck; --no-waiver negative=11 FAIL...)`；
生成器 CLI 本身不直接接受 `--no-waiver`。等价的直接 guard 命令：
`tools/mlvenv/bin/python tools/xmnpu_guard.py plan --summary --no-waiver
--elf-root artifacts/xmnpu/p2gemm_static/ab2b_w4a
artifacts/xmnpu/p2gemm_static/ab2b_w4a/tma_ab2b_w4a_d8k1n512.xkg`
必须 `FAIL (strict=True errors=11`。

W4a 单测覆盖：常量/几何、input 与 W3 逐字节相同、expected 全 8 行与 d=7
(256,2304)、candidate row 区分 A/B offset、plan 10 行/5 语义行/glyph、
ELF 复用 W2、合同唯一性、guard 8 个 W4A 硬码负向、ELF SHA 绑定、W4a 不能
claim W2、合同 meta 校验、artifact 篡改检测、strict/no-waiver、waiver 2+9=
11、runner pins/check/dry-run/脚本形状（锁与 SHA 门晚于 timeout 前）、
时间戳校验、8 行分类器（H1/row_mismatch/NaN/zero/缺失/短输出/None）、
比较器要求满 16384 B 且全 8 行逐字节、以及 monkeypatch `SD.adb`/
`SD.device_health` 的成功与失败路径（SHA 不符/缺失、垃圾输出、超时、
短输出、mkdir 冲突不误删、evidence 重复目录拒绝）。

## 7. 工作树夹具说明（不提交）

该 worktree 缺少被 `.gitignore` 忽略的目录。为运行测试建立只读 symlink：
- `tools/mlvenv -> <主仓>/tools/mlvenv`
- `artifacts -> <主仓>/artifacts`
- `tools/fsr4/tests -> <主仓>/tools/fsr4/tests`（QA fsr402 参考 npz）
- `tools/npu/out -> <主仓>/tools/npu/out`（QA runner 二进制）

这些 symlink 均未纳入提交，主机测试提交前已移除/不加入索引。设备单窗时
仅重新建立 `tools/mlvenv` 只读 symlink；W4a 夹具与证据位于 worktree 本地
`artifacts/xmnpu/p2gemm_static/`（ignored），未改主仓。测试结果均可按上述
命令在具备相同主仓夹具的环境复现。

## 8. 限制与遗留风险

- **设备单窗已 PASS**：20261229_031000 唯一窗口 `result.json` `ok=true`、
  `match=true`、`classification="h1_exact"`、`attempts=1`、`retry=false`、
  `variant_switch=false`；`out[0:16384]` 全 8 行与 expected 逐字节一致
  （`out_full_sha256 == expected_sha256`）。详见 §10。
- 共享 W2 ELF 的 11 个策略告警（2×ctrl + 9×sync）仍由既有 W2 P1 waiver
  覆盖；本轮不新增 waiver、不放宽旧合同，`--no-waiver` 仍 FAIL 11。
- 本次仅验证单节点 dispatch=8、K=1、B box8 的结构正确性（H1 全 8 行）；
  未做 W4b（K=8）、性能/吞吐测量、多 window 重复性统计。
- 远端 runner SHA 门依赖设备上 `sha256sum`/`awk` 可用；缺失或工具异常时
  脚本 fail-closed（不执行 kernel）。
- 本轮未做 W4b（K=8）或性能测量；未更新 SDK/路线图状态（超出本轮写范围）。
- `notes/xmnpu-p2-ab2b-w4a-design.md` 由设计分支提供，本分支未合入；本笔记
  按其规格与前置审计（`notes/xmnpu-p2-ab2b-w4a-prerequisites.md`）实现。

## 9. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ds_ab2b_w4a"
export PYTHONDONTWRITEBYTECODE=1
PY=tools/mlvenv/bin/python

$PY tools/xmnpu_p2_tma_probe_w4a.py --emit
$PY tools/xmnpu_p2_tma_probe_w4a.py --check
$PY tools/test_xmnpu_p2_tma_probe_w4a.py
$PY tools/test_xmnpu_guard.py
$PY tools/test_xmnpu_p2_tma_probe_w2.py
$PY tools/test_xmnpu_p2_tma_probe_w3.py
$PY tools/xmnpu_p2_tma_probe_w4a_run.py --check
$PY tools/xmnpu_p2_tma_probe_w4a_run.py --dry-run --timestamp 20261229_120000

# 直接 guard strict / no-waiver 负向（后者必须 FAIL errors=11）
$PY tools/xmnpu_guard.py plan --summary \
  --elf-root artifacts/xmnpu/p2gemm_static/ab2b_w4a \
  artifacts/xmnpu/p2gemm_static/ab2b_w4a/tma_ab2b_w4a_d8k1n512.xkg
$PY tools/xmnpu_guard.py plan --summary --no-waiver \
  --elf-root artifacts/xmnpu/p2gemm_static/ab2b_w4a \
  artifacts/xmnpu/p2gemm_static/ab2b_w4a/tma_ab2b_w4a_d8k1n512.xkg

# 设备单窗已于 20261229_031000 执行一次（PASS，见 §10）；禁止再次执行。
```

## 10. 设备唯一单窗结果（2026-12-29，lead 批准）

### 命令与退出码

在 `.worktrees/ds_ab2b_w4a` 下按序执行（仅一次窗口）：

1. `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4a_run.py --check`
   → exit 0，`TMA PROBE-AB2b-W4a RUN PRECHECK: PASS`
   （strict PASS `errors=0 waived=11`；no-waiver 负向保持 FAIL 11）
2. `... --dry-run --timestamp 20261229_031000` → exit 0，未调用 adb/su，
   未产生 evidence 目录
3. `timeout 300 tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4a_run.py
   --run --confirm-window --timestamp 20261229_031000` → **exit 0**，
   `SINGLE-WINDOW TMA PROBE-AB2b-W4a: PASS`

设备：`192.168.233.158:5555`，M367FC，boot_id
`26dedf3e-08ea-45fa-84f7-a615a0c1101a`（运行前 lead 03:05:41 锁内复检），
uid=0（ksu context），无并发 xmnpu/kgraph/fsr4 进程。

### 结果摘要

- attempts=1，retry=false，variant_switch=false，`failed_at=null`，
  `error=null`，`output_size_ok=true`，`output_bytes=16384`，
  `compare_bytes=16384`，`compare_range="out[0:16384]"`，
  `undefined_rows=[]`
- `out.bin` 16384 B；`out_full_sha256` =
  `out_sha256` = `expected_sha256` =
  `66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2`
- `out[0:16384]` 全 8 行逐字节比较：**全部 `match_expected=true`**，
  每行 `classification="h1_exact"`，总体 `classification="h1_exact"`、
  `match=true`
- 结果解释：dispatch=8 时 block d 使用 A row d、B row d 并写 C row d，
  d=7 不 fault；H1 在 dispatch=8 确认。

| 行 d | lane0 | lane1 | (L,R) | 分类 |
|---|---|---|---|---|
| 0 | 2.0 | 4.0 | (2,2) | h1_exact |
| 1 | 4.0 | 12.0 | (4,3) | h1_exact |
| 2 | 8.0 | 32.0 | (8,4) | h1_exact |
| 3 | 16.0 | 80.0 | (16,5) | h1_exact |
| 4 | 32.0 | 192.0 | (32,6) | h1_exact |
| 5 | 64.0 | 448.0 | (64,7) | h1_exact |
| 6 | 128.0 | 1024.0 | (128,8) | h1_exact |
| 7 | 256.0 | 2304.0 | (256,9) | h1_exact |

每行 `nonzero_count=2`、`nan_count=0`、`inf_count=0`、`all_zero=false`。

### runner / 健康 / 清理证据

- runner SHA（脚本在 `.devlock` 内 `sha256sum` 计算并比对，非仅记录）：
  `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`，
  `remote_runner_sha_ok=true`，`remote_runner_sha_recorded_only=false`；
  `runner.txt`：`LOCK_ACQUIRED=1`、`RUNNER_SHA_VERIFIED=1`、
  `RUNNER_RC=0`、`graph-launch nodes=1 iters=1 avg=1.354 ms`、
  `instantiate ... (0.326 ms)`；`runner.elapsed_s=0.14`
- health_before：`ok=true`，boot_id
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a`，uptime
  `947758.22 6887623.10`，uid=0(root) ksu，`problems=[]`
- health_after：`ok=true`，同一 boot_id，uptime
  `947758.66 6887627.01`，uid=0(root) ksu，`problems=[]`；
  `transition_problems=[]`（无重启、无 root 丢失）
- 清理：`cleanup.skipped=false`、`cleanup.ok=true`、`cleanup.rc=0`，仅删除
  本轮远端时间戳目录
  `/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_w4a_20261229_031000`；
  未触发 FROZEN，未产生 `FROZEN.json`
- 时间：`started=2026-12-29 03:06:21`，`finished=2026-12-29 03:06:22`

### 证据目录与文件 SHA256

证据目录：
`artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w4a_20261229_031000/`

> **归档路径补注（2026-12-29，Q54 低-1 / lead 补充）**：上句为 runner 原始生成路径（仅存于 `.worktrees/ds_ab2b_w4a` 工作树）；主仓归档目录为 `artifacts/xmnpu/qa/ab2b_w4a_evidence_20261229_031000/`，两处 8 文件逐字节一致（Q54 已核对，`sha256sums.txt` sha `ac1f0a5b…`）。静态产物 `meta.json` 的 `device_verified=false` 与 plan 头 "device NOT RUN" 为跑前静态生成态（低-2），设备 PASS 以 result.json/本节为准。

| 文件 | 大小 | SHA256 |
|---|---|---|
| `result.json` | 9958 B | `0ff698547fe712a0dbc5723686be691420791451f1ac330645c0a3b1c1fc6929` |
| `out.bin` | 16384 B | `66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2` |
| `runner.txt` | 1346 B | `2dad71a427027972bb79dd504b3e865518b98d6d7fe251bd49e9ef3fc68be288` |
| `health_before.json` | 396 B | `f86f8a55354f39401060febaa255bdc91ecf3f6892d0c78ef877595de3106e72` |
| `health_after.json` | 396 B | `633cd72d3cc5601029bc81edfbd578c3b94ea2de93f2bcae0c3c269e0f54f5bd` |
| `guard_summary.txt` | 2918 B | `b5f64298f70aaffafa795d99210f6aade9279f8a085606f9bdd332656d9405dc` |
| `sha256sums.txt` | 1128 B | `ac1f0a5b6fdf45cb4ecd047e925636f91834449bc0e45ccab1fe9923887c4c3a` |
| `run_tma_probe_ab2b_w4a.sh` | 976 B | `638538a0874fcb7dc96bd41b6131c40eb9ea4daa920b3eb686f92643bd3858e1` |
