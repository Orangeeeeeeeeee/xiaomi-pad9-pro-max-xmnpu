# xmnpu P2-AB2b-W2：B box8 + dispatch=2、K=1 单变量隔离探针（离线实现）

日期：2026-12-29（worktree `ds_ab2b_w2`，分支 `ds/p2-ab2b-w2`，基线 `cf7dcee`）
状态：**离线实现/静态合同/单测全部完成；device NOT RUN；唯一单窗待 lead 批准**。
设计：`notes/xmnpu-p2-ab2b-w2-design.md`（beam，worktree `beam_ab2b_w2_design`，86 行）。
本笔记记录 W2 设计落点、新冻结 SHA、guard 新合同、测试证据、判读矩阵与单窗准备度。

## 1. 设计要点（不猜 f00/f10/窗口）

单变量隔离：在已冻结的 AB2a / AB2b-B8 探针基础上，只把 **B box rows=1 → 8**
（B box=0x4000 B，窗口随之移到 `[0x8000,0xC000)`）并设 **dispatch=2**，
用 **K=1 单轮** 把词数固定为 128 词（便于与 AB2a 对照）。

| 项 | A | B | C |
|---|---|---|---|
| box / tensor rows | 1 / 8 | **8** / 8 | 1 / 8 |
| f00（TMA load 前置字） | `0x1b010` | `0x10` | — |
| f10（TMA store 后置字） | — | — | `0x1006` |
| VMEM 窗口 | `[0x0000,0x0800)` | `[0x8000,0xC000)` | `[0x4000,0x4800)` |
| TMA `p1:p2:p3` | `512,1,1:512,8,1,1:512,1,1,1` | `512,8,1:512,8,1,1:512,8,1,1` | `512,1,1:512,8,1,1:512,1,1,1` |

- A f00 / B f00 / C f10 / A,C 窗口均沿用已实测证据值，**无新 immediate 猜测**；
  B 窗口 `0x8000` 也只复用 AB2b-B8 的已冻结字 48（`0xD2000F0100008000`）。
- B 缓冲沿用 `subbuf b ab 16384 16384`（ab+0x4000；8×512 f32=16384 B）。
- launch：`block=512 dispatch=2 traversal=0 shared=0x20000`（`grid=[1,1,1]`）。
- plan 5 行语义（`tma_ab2b_w2_d2k1n512.xkg`）：
  `buf ab 32768 zero` / `subbuf a ab 0 16384` / `subbuf b ab 16384 16384` /
  `buf c 16384 zero` / 单 node `n0`（3 个 `arg=tma:*` + `arg=u32:0`×3）。

kernel `ProbeAb2bW2D2K1N512F32`：**128 词** = prefix 55（AB2a 前缀，word48 改为
`0xD2000F0100008000`）+ body 16（ramp 3 词 + K=1 单轮 8 词 + C store 5 词）+ suffix 44
（AB2a suffix）+ NOP pad 13；exit word 100。body：
`word55..57` ramp/load cfg/acc-zero，`word58..65` = `movi_v(9,0)`、a00 T=9、
`movi_v(2,0x8000)`、B cfg、a00 T=2、sync4 low=0、MUL、ADD（无 FMA），
`word66..70` = store base/cfg/a20 T=0/sync7/sync3。3-desc DemoAdd ABI（TMA slots 0/2/4，
u32 slots 6/7/8）与 u32 值 6/7/8 全部保持。
与设计文字的 3 处非语义偏差（见 meta `deviations_from_design`）：
1) ramp 词仍为已冻结 stock 编码（`movi_v(1,2)` 编码值 2）且 acc-zero 移到 word 57；
2) node 采用 canonical 顺序 `block=... dispatch=... traversal=... shared=...`；
3) plan 头注释与 `P2-AB2b-W2` marker 为新写文本。

## 2. 冻结产物与精确 SHA-256

生成器：`tools/xmnpu_p2_tma_probe_w2.py`（`--emit/--check/--dry-run/--list`，支持 `--out-dir`）。
产物目录：`artifacts/xmnpu/p2gemm_static/ab2b_w2/`（gitignored，可用 `--emit` 确定性重建）。

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `probe_ProbeAb2bW2D2K1N512F32_1b34824c65.elf` | 2656 | `1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b` |
| `tma_ab2b_w2_d2k1n512.xkg` | 888 | `2b82b539aa21e5373e925104c0682960893a0542646df9cbada1dc2a95f5e61c` |
| `tma_ab2b_w2_d2k1n512.input.bin` | 32768 | `e7a0f11f84551d2e63ff971d6c01bf3709858e5969f6d220b8c62ff3f6c7668c` |
| `tma_ab2b_w2_d2k1n512.expected.bin` | 4096 | `ecb216656c6900406b1058fa566f8970e836d2cc0546586450cc8c5d9f53033e` |
| `meta.json` | 12531 | `302730844572cfe081695fbed8bc7b90d3d8000410c802435baad0bc67372dc2` |
| `SHA256SUMS` | 474 | `cf793a1ebece12f1020eaf0d3175c34b1498aa22fa4d9c5435fad557bf303c75` |

**未复用** AB2b-B8 的 ELF/plan SHA（B8：ELF `2c789098…`、plan `97540bcb…`，192 词），
新 ELF/plan SHA 均为本次生成后冻结。

输入/oracle：
- A（8×512 f32）：仅 `A[0,0]=2.0`、`A[1,0]=3.0`，其余 `+0.0f`（A rows 2..7 不被消费）。
- B（8×512 f32）：row0 = sentinel `(-0.0,2,-2,0.5,-0.5,1,3,-1)` 平铺 512 lane；
  rows r=1..7 = `f32((r+1)*B0)` canary（故 row7 = `8*B0`，3·B7 = `24*B0`）。
- C 初值 0；**无偏移预期**（两步 f32 舍入，无 FMA）：
  `C[0,i]=rn(0+rn(2.0*B0[i]))`、`C[1,i]=rn(0+rn(3.0*B0[i]))`。
- expected = concat(C row0, C row1) 4096 B；**只比较 out[0:4096]**；C rows 2..7 未定义、不入
  oracle（runner 额外要求完整 out 16384 B 长度，rows 2..7 不比较）。
- sentinel 具体 lane：row0 `[+0.0,4,-4,1,-1,2,6,-2]`、row1 `[+0.0,6,-6,1.5,-1.5,3,9,-3]`
  （lane0：`2*-0.0=-0.0`，`+0.0 + -0.0 = +0.0`）。

## 3. Guard 新合同（旧合同/旧 SHA/旧 waived 语义与阈值未动）

- 新 template 合同：`tma_probe_ab2b_w2_f32`；新 plan 合同：`tma_probe_ab2b_w2_f32_plan`。
- 新 exact SHA：ELF `1b34824c…`、plan `2b82b539…`；进入 `TEMPLATE_ELF_CONTRACTS`、
  `TEMPLATE_CONTRACTS`、`REVIEWED_P1_ELF_SHA256`（仅该 exact ELF）。
- 新 non-waivable 代码：`PLAN_AB2B_W2_{SHA,ELF_SHA,ARGS,TMA,U32,BUFFER,LAUNCH,LAYOUT}`；任何
  plan-SHA waiver 都不能掩盖结构性错误。
- 结构检查：`_tp_check_gemm_ab2b_w2`（128 词布局、ABI slots/arg 元数据、body 16 词逐词、
  f00/f10/窗口 pinned 字、d44/d4c/a00/a20/T9/T2/d60 位置与计数、无 d02/d54、13 NOP pad、
  exit word 100）与 `_tma_ab2b_w2_plan_node_check`（6 args、3 TMA 几何、B/P1-P3 rows=8、
  窗口不相交与排序、buffers、block/grid/dispatch=2/traversal/share、5 行 plan 精确匹配）。
- **waived 预期 = 11**：`ISA_CTRL_UNVERIFIED`(d4c/06) ×2 + `ISA_SYNC_UNVERIFIED`(d60) ×9；
  `--no-waiver` 必须 `FAIL errors=11 waived=0`（rc!=0），实测一致。
- 旧 AB2a/Probe-A/B8 合同、SHA、waived 语义与阈值均未修改（测试回归见 §5）。

## 4. Result 判读矩阵（row1 观测 → 解释 → 下一步）

| 观测（out[2048:4096] / row1） | 解释 | 下一步 |
|---|---|---|
| row0=`2*B0`、row1=`3*B0`，无异常 | dispatch 不对 8 行 B 做行偏移（PASS，唯一验收格） | 可考虑 dispatch=8 × B box8 或 M8K8；非生产就绪 |
| row1=`3*B_r`，r=1..6 | dispatch 选中/偏移 B 源行（步长/行选择） | B 需 stride/row-select 语义或逐行 node |
| row1=`3*B7` | dispatch 偏移 B 并 clamp 到末行 | 同上去除偏移；用 canary 行区分 |
| row1=0 / NaN / 其它垃圾 | dispatch 按 8 行偏移越界或非法读 | 未解语义前不要用 dispatch×B box8 |
| 异常/超时/挂死 | 硬件不容忍 B 偏移越界 | 停止设备工作，离线分析；改逐行 node |
| row1=`3*B0` 但 row0 不匹配或 wrap 歧义 | 无偏移或硬件回绕到 B0，仍有歧义 | 需 16 行 W2' 或内存 canary 区分 |

runner 的 `result.json` 中记录 `row1` 诊断字段（`row1_sha256`、`row1_match_expected`、
`row1_all_zero`、`row1_nan_count`、`row1_match_canary_b7`、`classification`：
`expected_no_offset` / `canary_b7_offset_clamp` / `nan` / `zero` / `garbage_or_other` /
`short-output`），并附 `result_matrix`（6 条）。**PASS 只认完整 4096 B 与 expected 逐字节相等**；
其余一律 FAIL + `FROZEN.json`，不重试、不切 variant。

## 5. 测试/验证证据（全部主机离线，未触设备）

```bash
cd .worktrees/ds_ab2b_w2
TMPDIR="$PWD/.tmp" tools/mlvenv/bin/python -m unittest tools.test_xmnpu_p2_tma_probe_w2
# Ran 18 tests ... OK
TMPDIR="$PWD/.tmp" tools/mlvenv/bin/python -m unittest tools.test_xmnpu_guard
# Ran 214 tests ... OK
# AB2 系列（AB/AB1/AB1b/AB2 + tma_probe_a + tma_probe_ab2b + 新 W2）与 guard 合跑：
TMPDIR="$PWD/.tmp" tools/mlvenv/bin/python -m unittest \
  tools.test_xmnpu_guard tools.test_xmnpu_p2_gemm_ab tools.test_xmnpu_p2_gemm_ab1 \
  tools.test_xmnpu_p2_gemm_ab1_run tools.test_xmnpu_p2_gemm_ab1b \
  tools.test_xmnpu_p2_gemm_ab1b_run tools.test_xmnpu_p2_gemm_ab2 \
  tools.test_xmnpu_p2_gemm_ab2_run tools.test_xmnpu_p2_tma_probe_a \
  tools.test_xmnpu_p2_tma_probe_a_run tools.test_xmnpu_p2_tma_probe_ab2b \
  tools.test_xmnpu_p2_tma_probe_w2
# Ran 304 tests ... OK
TMPDIR="$PWD/.tmp" tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
# SUMMARY 26/26 PASS, total 35.6s
```

生成器/runner 主机预检：

```bash
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w2.py --emit      # 写入 artifacts/.../ab2b_w2
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w2.py --check
#   AB2bW2 CHECK: OK (artifacts/recipe)
#   PLAN ... PASS (strict=True errors=0 warnings=0 infos=0 waived=11)
#   PLAN ... FAIL (strict=True errors=11 warnings=0 infos=0 waived=0)
#   AB2bW2 GUARD: PASS (strict precheck; --no-waiver negative=11 FAIL; contract=tma_probe_ab2b_w2_f32_plan)
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w2_run.py --check
#   TMA PROBE-AB2b-W2 RUN PRECHECK: PASS
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w2_run.py --dry-run   # 只打印计划，不调用 adb/su
```

`--check` 同时验证：产物/recipe/SHA 匹配、strict guard PASS(waived=11)、`--no-waiver` 负例
11 FAIL；runner `--check/--dry-run` 只做主机预检，不触设备。

新增/修改文件（worktree 内）：
- 新增 `tools/xmnpu_p2_tma_probe_w2.py`、`tools/xmnpu_p2_tma_probe_w2_run.py`、
  `tools/test_xmnpu_p2_tma_probe_w2.py`、`notes/xmnpu-p2-ab2b-w2.md`；
- 修改 `tools/xmnpu_guard.py`（仅新增 W2 合同/常量/注册/检查器；旧条目零改动）。

## 6. 单窗准备度与风险

**准备度：可以进入唯一单窗（待 lead 明确批准后执行；本阶段严格 offline）。**
runner 签名仿 AB2b-B8：`--run --confirm-window`；boot_id 钉住（dry-run 显示
`approved_boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a`）、持 `/data/local/tmp/fsr4_npu/.devlock`
（`flock -x`）、`timeout 30`、单次尝试无重试/无 variant 切换、远端目录
`/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_w2_<ts>`、执行后清远端、保留
`artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w2_<ts>/`（result.json / runner.txt /
guard_summary.txt / health_*.json / out.bin / sha256sums.txt / run script）；异常写 `FROZEN.json` 即停。

风险：
- `dispatch × B box8` 行语义未经真机验证；B 窗口 `0x8000` 是推断的 `d2000f01` immediate，
  非字段解码。若 dispatch 按 `d*box_rows` 偏移 B，block1 会访问 8 行张量之外的 B 行，
  可能产生 0/NaN/垃圾、clamp 到 B7，或异常/挂死（故单窗、timeout、持锁、异常即停）。
- 只比较 C 前 4096 B（row0+row1）；rows 2..7 未定义。W2 PASS 不证明生产就绪/Gate M2，
  也不证明其它 B 几何下 dispatch 一致；wrap-to-B0 歧义需独立 canary 区分。
- 输入 sentinel 皆为简单精确值，oracle 对“两步 f32 舍入 vs FMA”不具区分力（K=1 单轮、
  仅一次加法）；它验证的是无偏移、B 形状与 dispatch 语义。
- 若单窗 row1 非 `3*B0`，按 §4 矩阵记录后停止，不做二次真机试错。

## 7. 唯一单窗结果（2026-12-29 01:06:53–01:06:54，lead 批准，仅一次，无重试）

命令（在 `.worktrees/ds_ab2b_w2`，lead 批准后唯一一次执行）：

```bash
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w2_run.py --run --confirm-window --timestamp 20261229_011000
```

- **结果：compare FAIL；runner exit code=2（非零即停，无重试、无 variant 切换、attempts=1）**。
  runner 进程 rc=0/adb rc=0、`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`、运行 1.054 ms、
  整体 `elapsed_s=0.126`（01:06:53→01:06:54）；`FROZEN.json` 已写入（failed_at=compare）。
- 证据目录：`artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w2_20261229_011000/`
  （result.json 260f7758…、FROZEN.json 24ce19b0…、out.bin 61b974a5…、runner.txt cf8c6363…、
  guard_summary.txt 2bad8979…、health_before/after.json、run_tma_probe_ab2b_w2.sh、
  sha256sums.txt）；`result.json` 校验和清账见该目录 `sha256sums.txt`。
- 设备健康：before/after `boot_id` 均 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`（未重启），
  `id` 均 `uid=0(root)`，health ok / problems=[]，`transition_problems=[]`；
  远端目录 `/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_w2_20261229_011000`
  已 `rm -rf` 清理（cleanup `ok=true rc=0 skipped=false`），证据保留在本地。
- 输出：out 16384 B（`output_size_ok=true`），full sha256 `61b974a5fa714f8e5441be6758d797eba2f84a53f1ea9d94af37aeb026bcfd4e`；
  比较区间 `out[0:4096]` sha256 `be5f395d8725659ec703ff8e98978d46e99b375d65a77cdd2541d8d72dc0f197`
  ≠ expected `ecb216656c6900406b1058fa566f8970e836d2cc0546586450cc8c5d9f53033e`。
- 逐行分析（host 离线事后分析）：
  - **C row0 精确等于 expected row0**（`2.0*B0`；sha256 `589d7245f001e02c90fbe74e68a3b3c9d5c21fba7da657c6cdd7b6c64a048472`）。
  - **C row1 = `6*B0` = `3*B1` 逐字节精确**（前 8 值 `0,12,-12,3,-3,6,18,-6`；
    sha256 `43e7765b7a96f7532548f92a8a95e6c1ebee96e95873799ac2c5159276bfd6ea`），
    不是 expected row1（`3*B0 = 0,6,-6,1.5,-1.5,3,9,-3`）。即 row1 = `3.0*B_row1`；
    也可等价写成 `2.0*B_row2`（B 行 canary 为线性倍数 `(r+1)*B0`，二者数值相同，仅凭本输入
    无法区分「A、B 均按 block 偏移 1 行」与「A 不偏移、B 偏移 2 行」）。
  - C rows 2..7 全零（未写入，不入 oracle）；无 NaN、无截断、无异常/挂死。
  - 按 §4 矩阵：属于 **`row1=3*B_r, r=1`（dispatch 偏移 B 源行/步长/行选择）** 分支，
    而非 `expected_no_offset`；runner 内置诊断只检查 `3*B7`，故 `classification` 记为
    `garbage_or_other`（见下方限制），人工分析按矩阵应归 r=1 行。
- 含义/影响：**"dispatch=2 且 B box8 时两 block 复用同一 B row0、row1=3*B0" 的预期被否证**。
  dispatch 在该几何下对源行/输出行施加了行偏移（C row1 被 block1 写入；B 至少偏移 1 行，
  与 A 同时偏移 1 行最自然，但线性 canary 留下 A0·B2 的歧义）。B 读取仍在 B 缓冲 8 行内
  （0x8000..0xC000），未观察到 OOB/健康异常。因此 dispatch×B box8 不能在未补偿行偏移时
  用于“同一 B 被多 block 复用”的 tile 语义；若要用，需要 stride/row-select 或逐行 node 方案。
- 限制：单窗仅一次、无重试；B sentinel 为线性倍数导致偏移归属歧义；runner 的
  `row1_match_canary_b7` 只覆盖 B7，未单列 r=1..6（本次证据 `result.json` 保持原样未改写，
  事后分析见本节）。如需区分行偏移归属，需重新设计非线性的 B 行 sentinel 探针（新设计/新单窗）。

> 证据路径说明（R118 集成核对）：本次单窗 result.json 内 `evidence_dir` 为执行时 worktree 路径（`.../.worktrees/ds_ab2b_w2/artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w2_20261229_011000`），不改写历史字段；主仓副本位于 `artifacts/xmnpu/qa/ab2b_w2_evidence_20261229_011000/`，产物位于 `artifacts/xmnpu/p2gemm_static/ab2b_w2/`。
