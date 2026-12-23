# xmnpu 守卫独立审查报告：P2 gemm-static outer（S1/S2）与 tma_loop v5

- 审查人：kc-guard3（xmnpu 守卫子代理）
- 审查时间：2026-12-23 13:00–13:15 CST
- 范围：只读离线审查；**未接触真机、未执行任何 NPU 命令、未修改仓库任何既有文件**。本文件是唯一新增文件。
- 审查时磁盘 SHA 与 lead 来件逐一相符（`sha256sum` 复核；`xmnpu_guard.py` 本会话只读，sha256=`6afee23ab3f83a7b8dd8e24b8f21bc179ee73ae38538f494afd01b612bb3e454`；v5 说明 note 最后修改 13:02、生成器 12:59，审查期间未变）。
- 结论：**S1 / S2-K2 / S2-K4 / v5-static8 可按精确 SHA 登记为离线已验证的 device 候选（K4 的 5 行 A box 是新变量，需首跑关注）；v5-loop8 不建议登记，保持拒绝（仅离线候选）；旧根 gemm_static K1–K3 应标记为 superseded / 不得再上真机。** 全部 findings 均为 policy（无 hard），登记后 strict 模式 PASS（waived warnings），但 `--no-waiver` 永远 FAIL（设计如此）。

> 所有一次性解析/验算/负例脚本都只放在 `/tmp/kcrev/`，未入库；作者测试只读运行。没有替作者改 ELF、plan、meta、测试或文档。

---

## 1. 审查对象与 SHA 清单

## 1.1 新族（本次建议登记）

| 对象 | 文件 | SHA-256（审查时磁盘值） | 计划 arg/几何 |
|---|---|---|---|
| P-G1-S1 K1 ELF | `artifacts/xmnpu/p2gemm_static/s1/probe_ProbeGemmOuterStaticK1F32_a1d1ffc016.elf` | `a1d1ffc016dba54758da73963bc216679724ff6a880684dbd7a8188ecb32f663` | — |
| P-G1-S1 K1 plan | `artifacts/xmnpu/p2gemm_static/s1/gemm_static_s1.xkg` | `7bb675104ba5f723c8167281d2d229f37896240a7876f8337d307a23601a475b` | `arg=tma:inp:...512,4...` + `arg=tma:out:...512,1...` + `arg=u64:1`; `block=512 dispatch=1 traversal=0 shared=0x20000` |
| P-G1-S2 K2 ELF | `artifacts/xmnpu/p2gemm_static/s2/probe_ProbeGemmOuterStaticK2F32_a0b307e57d.elf` | `a0b307e57d695bfa009be89986b51082033fd38c3c54808e6c668bbb4852360e` | — |
| P-G1-S2 K2 plan | `artifacts/xmnpu/p2gemm_static/s2/gemm_static_s2.xkg` | `e990533872bd2d0dfa06d0955e538781e959486ba5285a9533b91e9a931c16ee` | 同上，`arg=u64:2` |
| P-G1-S2 K4 ELF | `artifacts/xmnpu/p2gemm_static/s2/probe_ProbeGemmOuterStaticK4F32_111d70b229.elf` | `111d70b2290cb0734deaee25ac879c45174e1d31a48aca901bf97753945fd4ec` | — |
| P-G1-S2 K4 plan | `artifacts/xmnpu/p2gemm_static/s2/gemm_static_s4.xkg` | `a409a7042f2c39c2988e64c5797a48c2211db329698243537228830db36e439a` | `inp` box `512,5`、`buf inp 10240`、`arg=u64:4` |
| v5 static8 ELF | `artifacts/xmnpu/p2tmaloop_v5/probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf` | `61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde` | — |
| v5 static8 plan | `artifacts/xmnpu/p2tmaloop_v5/pl2a_v5_static8.xkg` | `854c393cacd5b93901aed496df096c21539c5eae9544545c04bad4bf990f39a5` | 两路 `arg=tma:...512,8...`、`arg=u32:0 arg=u32:0`；`block=512 dispatch=1 traversal=0 shared=0x20000` |

命名注意：新 S2 目录里 **K4 变体的 plan 名为 `gemm_static_s4.xkg`**（不是 s2.xkg）；旧根另有 `gemm_static_k1/k2/k3.xkg`，见 §6。

## 1.2 建议保持不登记 / 冻结

| 对象 | 文件 | SHA-256 | 结论 |
|---|---|---|---|
| v5 loop8 ELF | `artifacts/xmnpu/p2tmaloop_v5/probe_ProbeTmaLoopV5Loop8F32_940297cf2d.elf` | `940297cf2d261b9575e2885687e24d0ed471ef9ef8de44eb92833dc268ce932e` | **不登记**（device_allowed=false） |
| v5 loop8 plan | `artifacts/xmnpu/p2tmaloop_v5/pl2a_v5_loop8.xkg` | `ce79ab0e977a9a2abd9d4062be76eca20b200a2c76628eeaa1491cebe9e376c6` | **不登记** |
| 旧根 K1–K3 | `artifacts/xmnpu/p2gemm_static/probe_ProbeGemmStaticK{1,2,3}F32_*.elf` + `gemm_static_k{1,2,3}.xkg` | 已登记于 §9.46（ELF：`1868bae3…`、`bf523b21…`、`4b4d648f…`；plan：`eae140ca…`、`255b4d5b…`、`29fa4898…`） | 已被新族取代，建议标 superseded / 不再上真机 |

---

## 2. 守卫 findings（独立运行，不照抄作者）

### 2.1 当前实际结果（未改集合）

命令：`tools/mlvenv/bin/python tools/xmnpu_guard.py {elf|plan} <path> --no-waiver`
（普通模式默认 waiver；当前新 SHA 未登记，故默认/--no-waiver 均 FAIL 且 `waived=0`，没有“普通模式绿”的差异——**当前全部红**）

| 目标 | errors | warnings | waived | finding codes（均为 policy） |
|---|---|---|---|---|
| S1 ELF | 12 | 0 | 0 | `ISA_SYNC_UNVERIFIED x10` + `ISA_CTRL_UNVERIFIED x2` |
| S1 plan | 12 | 0 | 0 | 同内嵌 ELF，无额外 `PLAN_*` |
| S2 K2 ELF | 13 | 0 | 0 | `ISA_SYNC_UNVERIFIED x11` + `ISA_CTRL_UNVERIFIED x2` |
| S2 K2 plan | 13 | 0 | 0 | 同 |
| S2 K4 ELF | 15 | 0 | 0 | `ISA_SYNC_UNVERIFIED x13` + `ISA_CTRL_UNVERIFIED x2` |
| S2 K4 plan | 15 | 0 | 0 | 同 |
| v5 static8 ELF | 18 | 0 | 0 | `ISA_SYNC_UNVERIFIED x16` + `ISA_CTRL_UNVERIFIED x2` |
| v5 static8 plan | 18 | 0 | 0 | 同 |
| v5 loop8 ELF | 13 | 0 | 0 | `ISA_SYNC_UNVERIFIED x11` + `ISA_CTRL_UNVERIFIED x2` |
| v5 loop8 plan | 13 | 0 | 0 | 同 |

- **hard findings：0**。`ISA_SYNC_UNVERIFIED` / `ISA_CTRL_UNVERIFIED` 都是 policy 类；前者是 d60 同步变体未验证，后者是 d4c/06 marker。
- 与 lead 提供的“static8 strict 当前 18 errors”一致。
- `--lax` 下当前会 PASS（policy findings 降为 WARN）——**`--lax` 通过不等于可登记/可上真机**；v5 作者测试用的就是 `--lax`，不要据此推断 guard 已经放行。

### 2.2 登记后行为（在 /tmp 包装脚本内内存加 SHA 模拟，未改仓库）

模拟把 4 个 ELF 放入 `BASELINE_ELF_SHA256`（等价于 `REVIEWED_P1_ELF_SHA256` 合并生效）后，S1/K2/K4/static8 的 ELF 与 plan 全部 `PASS（strict=True errors=0 waived=12/13/15/18）`；loop8 若也登记则也会 PASS（这正是不能登记它的原因之一）。

关键细节（已用进程内补丁实测）：
- **plan 要 PASS，只需 `plan` 文件 SHA 在 `BASELINE_PLAN_SHA256`，或内嵌 ELF 的 SHA 已登记**；两者任一即可（ELF-only 时 plan waived warnings 归到 ELF；plan-only 时归到 plan）。
- **ELF 要 PASS，只有 ELF SHA 登记才有效**，plan SHA 登记帮不了 ELF。
- 因此“零 findings”的**最小集合**是 4 个 ELF SHA；plan SHA 用于 provenance/baseline corpus，建议一并登记但不构成零 findings 的必要条件。
- `tools/xmnpu_preflight.py` **默认不启用 waiver**（`--allow-waiver` 才启用）；即使登记后，不带该选项仍 FAIL（实测旧根 gemm_static_k1：默认 FAIL errors=2，`--allow-waiver` PASS waived=11）。设备窗口前的 preflight 命令必须显式带 `--allow-waiver`。
- `xmnpu_guard.py --no-waiver` 永远 FAIL 是设计预期（policy waiver 被关闭），不能作为“登记失败”的证据。

### 2.3 精确登记建议

#### A. `REVIEWED_P1_ELF_SHA256`（`Dict[str, str]`，SHA→证据说明）

按 guard 现有结构加入 4 条（**SHA 必须逐字复制**）：

```text
'a1d1ffc016dba54758da73963bc216679724ff6a880684dbd7a8188ecb32f663':
    'artifacts/xmnpu/p2gemm_static/s1/probe_ProbeGemmOuterStaticK1F32_a1d1ffc016.elf (kc-elem P2 outer-static K1; 1 output row; count arg read but unused; expected byte-exact; device NOT RUN; notes/xmnpu-p2-gemm-static.md, guard §9.48)',
'a0b307e57d695bfa009be89986b51082033fd38c3c54808e6c668bbb4852360e':
    'artifacts/xmnpu/p2gemm_static/s2/probe_ProbeGemmOuterStaticK2F32_a0b307e57d.elf (kc-elem P2 outer-static K2; 1 output row; count arg read but unused; expected byte-exact; device NOT RUN; notes/xmnpu-p2-gemm-static.md, guard §9.48)',
'111d70b2290cb0734deaee25ac879c45174e1d31a48aca901bf97753945fd4ec':
    'artifacts/xmnpu/p2gemm_static/s2/probe_ProbeGemmOuterStaticK4F32_111d70b229.elf (kc-elem P2 outer-static K4; 1 output row; A box 512x5; count arg read but unused; expected byte-exact; device NOT RUN; notes/xmnpu-p2-gemm-static.md, guard §9.48)',
'61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde':
    'artifacts/xmnpu/p2tmaloop_v5/probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf (kc-asm P2 v5 static8; linear stock unary diff, no loop/backedge; 8 output rows; expected byte-exact; device NOT RUN; notes/xmnpu-p2-tmaloop-v5.md, guard §9.48)',
```

#### B. `BASELINE_PLAN_SHA256`（`frozenset`，仅精确 SHA）

```text
'7bb675104ba5f723c8167281d2d229f37896240a7876f8337d307a23601a475b',  # gemm_static_s1.xkg (outer-static K1)
'e990533872bd2d0dfa06d0955e538781e959486ba5285a9533b91e9a931c16ee',  # gemm_static_s2.xkg (outer-static K2)
'a409a7042f2c39c2988e64c5797a48c2211db329698243537228830db36e439a',  # gemm_static_s4.xkg (outer-static K4)
'854c393cacd5b93901aed496df096c21539c5eae9544545c04bad4bf990f39a5',  # pl2a_v5_static8.xkg (v5 static8)
```

#### C. 明确不加

- loop8：`940297cf2d261b9575e2885687e24d0ed471ef9ef8de44eb92833dc268ce932e`（ELF）、`ce79ab0e977a9a2abd9d4062be76eca20b200a2c76628eeaa1491cebe9e376c6`（plan）**不要加入任何 waiver 集合**。
- 旧根 K1–K3：建议保留原条目但加注 superseded，或由 lead 决定移除；**不要因为新族存在就把旧根当 device 候选**。

登记后自检命令：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
# 新 4 个 ELF + 4 个 plan 应各自 strict PASS（waived warnings，errors=0）
$PY tools/xmnpu_guard.py elf artifacts/xmnpu/p2gemm_static/s1/probe_ProbeGemmOuterStaticK1F32_a1d1ffc016.elf --summary
$PY tools/xmnpu_guard.py plan artifacts/xmnpu/p2gemm_static/s1/gemm_static_s1.xkg --summary
$PY tools/xmnpu_guard.py elf artifacts/xmnpu/p2gemm_static/s2/probe_ProbeGemmOuterStaticK2F32_a0b307e57d.elf --summary
$PY tools/xmnpu_guard.py plan artifacts/xmnpu/p2gemm_static/s2/gemm_static_s2.xkg --summary
$PY tools/xmnpu_guard.py elf artifacts/xmnpu/p2gemm_static/s2/probe_ProbeGemmOuterStaticK4F32_111d70b229.elf --summary
$PY tools/xmnpu_guard.py plan artifacts/xmnpu/p2gemm_static/s2/gemm_static_s4.xkg --summary
$PY tools/xmnpu_guard.py elf artifacts/xmnpu/p2tmaloop_v5/probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf --summary
$PY tools/xmnpu_guard.py plan artifacts/xmnpu/p2tmaloop_v5/pl2a_v5_static8.xkg --summary
# preflight 必须显式 --allow-waiver（默认 no-waiver 会 FAIL）
$PY tools/xmnpu_preflight.py --allow-waiver --summary \
  artifacts/xmnpu/p2gemm_static/s1/gemm_static_s1.xkg \
  artifacts/xmnpu/p2gemm_static/s2/gemm_static_s2.xkg \
  artifacts/xmnpu/p2gemm_static/s2/gemm_static_s4.xkg \
  artifacts/xmnpu/p2tmaloop_v5/pl2a_v5_static8.xkg
# --no-waiver 仍会 FAIL（预期，不是回归）
$PY tools/xmnpu_guard.py elf artifacts/xmnpu/p2gemm_static/s1/probe_ProbeGemmOuterStaticK1F32_a1d1ffc016.elf --no-waiver
```

---

## 3. 独立解析：ABI / 段 / 参数 / 内存几何

脚本：`/tmp/kcrev/inspect_targets.py`（基于仓库 `tools/xmnpu_isa.py` 字段解析及 ELF 头/符号/section 直接读取；未 import 作者 expected 生成器）。

### 3.1 ELF 元数据

| 项目 | S1 K1 | S2 K2 | S2 K4 | v5 static8 | v5 loop8 |
|---|---|---|---|---|---|
| code words（.k_text） | 80 (640 B) | 96 (768 B) | 112 (896 B) | 144 (1152 B) | 96 (768 B) |
| ABI header（独立解析） | `1c0a00012026000018000000` | 同左 | 同左 | `1c0b00012026000018000000` | `1c0a00012026000018000000` |
| sreg / vreg / dsmem（128B units） | 28 / 10 / 128 | 28 / 10 / 128 | 28 / 10 / 128 | 28 / **11** / 128 | 28 / 10 / 128 |
| k_arg bytes | 3×u64（slot0/2/4），`000302030403` | 同左 | 同左 | `0003020304020502`（TMA A/C + 2×u32 slot4/5） | 3×u64，`000302030403` |
| info word2 | 7 | 7 | 7 | 7 | 7 |
| `.bss` size | 0x20000 | 0x20000 | 0x20000 | 0x20000 | 0x20000 |
| dsmem 符号 | 无（与旧根相同） | 无 | 无 | 有，131072 | 有，131072 |
| control/mode | 0x2620 / 0x18 | 同 | 同 | 同 | 同 |

结论：ABI 字段自洽，无 hard 级 ABI 矛盾；vreg=11 是 v5 插入 v10 后如实增加；`.bss` 与 plan `shared=0x20000` 一致。S1/S2 缺少 `llvm.xmnpu.kernel.<name>.dsmem` 符号，但与已登记的旧根 K1–K3 相同（旧根已有先例），且 `.bss` 大小和 ABI dsmem 字段正确，不构成新风险；建议在 §9.48 文字里点明。

### 3.2 内存几何与 plan 一致性

| 项目 | S1 K1 | S2 K2 | S2 K4 | v5 static8 | v5 loop8 |
|---|---|---|---|---|---|
| 输入行数（buf 大小 / 2048） | 4（8192 B；实际只用行0+1） | 4（8192 B；用行0+2） | 5（10240 B；全用） | 8（16384 B） | 8（16384 B） |
| A TMA box | 512×4×1 | 512×4×1 | 512×5×1 | 512×8×1 | 512×8×1 |
| 输出行数 / buf 大小 | 1 / 2048 B | 1 / 2048 B | 1 / 2048 B | 8 / 16384 B | 8 / 16384 B |
| C TMA box | 512×1×1 | 512×1×1 | 512×1×1 | 512×8×1 | 512×8×1 |
| block/dispatch/traversal | 512/1/0 | 512/1/0 | 512/1/0 | 512/1/0 | 512/1/0 |
| shared == `.bss` | 是（0x20000） | 是 | 是 | 是 | 是 |
| count 绑定 | `arg=u64:1`（w8 读入但语义上不使用） | `u64:2`（未使用） | `u64:4`（未使用） | `arg=u32:0 arg=u32:0`（与 stock 一致） | `arg=u64:8`（真实循环次数） |

- S1/S2 的 `buf inp` 大小与 box 行数一致（K1/K2=4 行，K4=5 行）；`buf out` 与 C box（1 行）一致。两者与 stock unary 的 8 行 A box 不同，但 A_SETUP 的逐 lane 偏移是按每次迭代设置的，静态展开不依赖 8 行 box；P-G1 失败原因、以及 K4 的 5 行 box 都从没在真机上验证过（见 §5 风险）。
- S1/S2 的 `count` 参数在 ELF 中确有 w8 `d02/13` 读取（slot4），但正文没有基于 count 的分支/循环；值 1/2/4 与 plan 的 `u64` 类型一致。**这是“计数读保留、控制流去除”的探针设计，不是语义错误**；但也意味着 count 值本身不被验证，guard 也不校验 plan 的 arg 值（见负例 §7）。
- v5 static8 与 stock unary 使用同一套 4 参数布局（两路 TMA + 2×u32 dummy），与 stock/lowering 语义一致；`block=512 dispatch=1 traversal=0` 与 stock 一致。

---

## 4. 预期值独立验算（numpy，逐字节）

参考实现（不 import 作者 `expected` 生成器）：按 plan 的输入行布局把 `inp` 解释为 row-major `float32` 行；用 numpy `float32` 计算（先乘后加，不做 FMA），再 `tobytes()` 与作者 `expected.bin` 比较。

| 探针 | 参考公式 | 用到的输入行 | 结果 | 作者 expected SHA |
|---|---|---|---|---|
| S1 K1 | `out[i] = fl(x[0,0] * x[1,i])` | 行 0,1（输入共 4 行，行2–3 未用） | **2048 B 逐字节相等** | `ecf96604…` |
| S2 K2 | `out[i] = fl(fl(x[0,0]*x[1,i]) + fl(x[0,1]*x[2,i]))` | 行 0,1,2（输入 4 行，行3 未用） | **2048 B 逐字节相等**；与 P-G1 count=2 expected 也相等 | `65a30833…` |
| S2 K4 | `sum_{k=0..3} fl(x[0,k]*x[1+k,i])` 顺序累加 | 行 0..4（输入 5 行，全用） | **2048 B 逐字节相等** | `c75a99d3…` |
| v5 static8 | `out[i] = fl(x[i] + 1.0f)`，8 行 ×512 | 全部 8 行 | **16384 B 逐字节相等**，8/8 行均相等 | `06d97fbc…` |
| v5 loop8 | 同 static8（count=8） | 全部 8 行 | **16384 B 逐字节相等**，8/8 行均相等 | `9cdc6611…` |

- 另外核对：S1 的输入与 expected 均与 P-G1 count=1 的 input/expected 逐字节相同（P-G1 只是结构不同）；S1 的 `inp` 8192 B 只写了前 2 行为有效数据，输入几何仍是 4 行 box，这是有意复用 P-G1 输入。
- 无 NaN/Inf 异常、无越界读行；K>1 的顺序累加关系明确（MUL + ADD 分开，不是 FMA），没有发现 expected 算错。
- **语义前提（不是算错）**：S1/S2 的 A 标量广播依赖 `a00 T=5` 对“全 lane 同值的 uniform 偏移寄存器 v5”按广播方式取数；stock 的 A_SETUP 是用 ramp 逐 lane 地址，P-G1 正是验证这一假设的探针（且真机 count=1 曾 FAIL）。因此 expected 与“P-G1 设计语义”一致，但该硬件行为仍属待验证假设，§5 的风险条目必须保留。

---

## 5. 危险面与控制流审查

### 5.1 每个 ELF 的控制流/同步/存储

| 探针 | 循环/回边 | 分支（d44/d54） | d4c/06 marker | non-verified d60 sync 变体（独立枚举） | store wait 形式 |
|---|---|---|---|---|---|
| S1 K1 | **无**（无 d4c/02；无 d02/13 更新） | 无 | 2 处（w54 及 C_SETUP 前缀） | 共 10：`(b4=2,b5l=1,low0)x2`、`(0,3,0)x2`、`(2,3,0)x2`、`(1,7,0)x2`、`(1,4,0x7000)x2` | 最后一种即 store-wait（`d60/01`, b5l=4, low=0x7000）；与 stock 同款 |
| S2 K2 | **无**（K2 为两组固定展开，无回边） | 无 | 2 | 共 11（同上，`(1,4,0x7000)` 变为 x3） | 同上 |
| S2 K4 | **无**（四组固定展开） | 无 | 2 | 共 13（最后一种 x5） | 同上 |
| v5 static8 | **无**（纯线性 stock unary + 8 个 ADD） | 有 d44（stock 原有，w8→w32、w106→w131，均为 stock 控制流骨架，非新循环） | 2（w34/w102） | 共 16：stock 的 `low=0x7000` store-wait 变体等，全在 stock unary 中出现过 | 与 stock 相同（8 行输出，逐行 store wait） |
| v5 loop8 | **有**：w43..w54 循环体，w54 `d4c/02` disp=-11 回 w43；w8 读 count；w53 `d02/13` 递减 | 无新 d44；w61 d44 为 stock C_SETUP 前缀分支 | 2（w34/w57） | 共 11：loop 新增 `(1,7,0)`、`(1,4,low=0)`（b5l=4 的 store wait 在循环内）；**不是**已验证的 `low!=0` 形式 | 循环内每轮 b5l=4 low=0 store wait |

- 同步变体与 stock 一样属于“未验证变体”但不能推断为错误：stock unary 本身有大量同样的 policy 未验证同步；S1/S2/static8 在结构上是把 stock 已验证骨架与新配方（P-G1/static8 的 ADD 用 v10）组合；loop8 的 `d60/01 b5l=7 low=0` 与 `b5l=3 low=0` 每轮同步、`b5l=4 low=0` 循环内 store-wait 则是 **stock 中未出现过的全新组合**。
- 其他危险面逐项核对：
  - **非法描述符/负 offset**：所有 a00/a20 的地址寄存器初始为基址/ramp，迭代只做 +0x800 / +4（+4 仅 S1/S2 的 uniform 偏置），无负偏移。段偏移（0x180）无冲突。
  - **别名/覆盖**：A 区 0..0x4000、C 区 0x10000..0x14000，互不重叠；`.bss` 0x20000 足够；S1/S2 的 A box 4/5 行与 0x800 行距无重叠；C 1 行 0x800。
  - **越界写**：S1/S2 的 C box 512×1，只有 1 次 `a20 T=8`，写 2048 B，正好 1 行；v5 static8 8 次 a20 写满 16384 B；loop8 每轮 1 次 a20，count=8 时 8 行，**count>8 时 v4/v5 推进越过 A/C 区域 → 共享内存越界与潜在 fault**。
  - **越界读/未初始化读**：A box 用满输入行（S1/S2 的行未用只是冗余输入，不会读）；TMA 先把 A/C 载入 shared 再由 a00 读取，未发现读未初始化 shared 区的路径；但 loop8 的 `count=0` 会先执行一次正文（见下）。
  - **count 语义/零次循环**：loop8 的计数在正文尾部递减后判断（`d02/13` w53 + `d4c/02` w54），**零次保护缺失**：count=0 会先执行一轮（写入 row0，读 A row0/C row0），然后 count 下溢成 `0xffff…`，继续无限循环 → **设备挂死/重启风险，绝对禁止**。
  - **S1/S2 无循环**：已确认没有 d4c/02 回跳、没有 d00/06 类循环、没有基于 count 的分支；S1 从 P-G1 删除 words 50..55（两组 step、s12/s13=7、d02/13 递减、d4c/02 回边）以及尾部 NOP；S2-K2/K4 用固定偏移展开（每项一组 7 词 K 体），不含回边。独立 word diff 与作者 `stock_diff.json` 主张一致（见 §6）。
  - **d44 分支目标**：static8 w8→w32、w106→w131；loop8 w61→w86；loop8 回边 w54→w43；目标按字节偏移换算为 word index，均落在预期块首，无 off-by-one。
  - **未初始化共享**：S1/S2/static8 的 shared 区由 plan 的 TMA 描述符（A/C）填充；与 stock unary 的 buffer 流程相同；未发现 a00 读未写入区。loop8 count=8 时也全部覆盖；count≠8 时输出行的有效性依赖 count。

### 5.2 loop8 上真机前的额外因由 / 禁止（结论写进 §9.48）

**建议：保持不登记，guard 继续拒绝（fail-closed）；只作为离线候选，不进入任何 device 列表/脚本。** 若未来确要上真机，至少需满足：
1. **额外理由**：有明确的设备窗口与单次实验记录；ELF/plan 均精确 SHA 冻结；plan 的 count 必须是运行器强制/校验的常数（见下方禁止项）；先证明 `d60/01 b5l=7 low=0`、`d60/02 b5l=3 low=0` 与循环内 `d60/01 b5l=4 low=0` 同步变体在安全探针上可用（或先改为已验证的 `d60/01 reg0 low=0 b5l=1` 形式）；首跑必须带 timeout + 持锁，且只跑 count=1，再 2、再 8，逐级验证。
2. **禁止**：
   - 禁止 count=0（零次循环保护缺失，必然挂死/下溢）；禁止 count>8（A/C 越界）；禁止 count 非整型/未校验/由未验证的 plan 默认值提供。
   - 禁止把“plan 的 `arg=u64:8`”当作 guard 已强制的事实——guard 不校验 plan arg 值；必须由 runner 读 plan 字符串并断言 `arg=u64:N` 且 `1<=N<=8`，同时校验 ELF SHA 与 plan SHA 完全匹配（plan 被改字节仍可能过 guard，见 §7）。
   - 禁止只用 ELF SHA 登记而放宽 plan 检查；禁止通过 `--lax` 跑设备门禁；禁止无 timeout/无持锁/并发 NPU。
   - 禁止在未验证同步变体前把它当“已通过”；`d60/01 b5l=4 low=0` 的 store-wait 在循环内是 stock 未出现过的组合。
   - 禁止把 loop8 登记进 `REVIEWED_P1_ELF_SHA256` / `BASELINE_PLAN_SHA256` 作为“离线登记”后仍被设备脚本按目录扫描选中；若 lead 坚持要离线登记，必须同时加 ELF 模板契约（校验 count 绑定/loop 结构/zero-trip）和负测试，并标注 `device_allowed=false`，但**当前阶段建议不登记**。
3. **静态几何事实（不构成安全保证）**：count=8 时 v4 从 `v0`（0..0x7FC）逐轮 +0x800 到行 7、v5 从 `0x10000` 到行 7，恰好覆盖 8 行；A/C box 均为 8 行；所以**只有当 count 严格==8 时**预期才成立。

---

## 6. stock_diff 声称的逐词差异复核

- 独立 `difflib.SequenceMatcher`（`/tmp/kcrev/diff_words.py`）结果：
  - **S1 vs P-G1**：共同前缀 96→80；S1 精确删除 P-G1 words[50:56]（内部 step / d02/13 递减 / d4c/02 回边）与尾部 10 NOP；S1[50:80] == P-G1[56:86]。无其他改动。S2-K2/K4 是在 S1 的 w50 位置插入 5 词 K 体（K2 插 1 组共 7 词；K4 插 4 组共 14 词），其余结构相同；无循环/回边。**与作者说明一致。**
  - **v5 static8 vs stock unary ABSFloat**：`stock[0:35] == v5[0:35]`；v5 在 w35 插入 `0x7020af023f800000` = `movi_v v10, 1.0f`；stock 的 8 个 ABS 词位（[62,67,72,77,82,87,92,97]）逐一变成 `602/01 f32 ADD(mode=1, srcB=v10)`（v5 位 [63,68,73,78,83,88,93,98]）；`stock[98:143] → v5[99:144]`；v5 去掉 stock 末尾一个 NOP 以保持 144 词。合计 identical=135 / replaced=8 / inserted=1。**与 `stock_diff.json` 及 lead 给的形式（1 条 movi_v + 8 条 702/0a ABS→602/01 ADD(mode=1,srcB=v10)）一致。** 其中原 ABS 词 `0x7020Xf0a00000Y01` 改为 `0x6020Xf010000aY01`，v10 是唯一新 vreg。
  - **v5 loop8 vs stock unary**：作者 `stock_diff.json` 的字段表与独立解析一致（w8 `d02/13` 读 count、w43–w54 循环体、w53 `d02/13` 更新、w54 `d4c/02` 回跳、w55/56 tail sync、w57 marker、w58–60 cleanup、w61 d44→w86、w62–w84 C_SETUP、w85 last C、w86 EXIT、w87–95 NOP）；ABI vreg=10、k_arg 3×u64、`.bss=0x20000`、plan 3 参数/两路 8 行 box 均核实；"low=0 sync 配方"属实（loop 新增 5 个 low=0 变体，总 11 个 d60）。
  - 文档小瑕疵（不影响事实）：作者表里把 stock 的 d44 写作 `w106`，实际 stock 是 **w105**、v5 才是 w106（目标随插入平移后仍一致）；`movi_v v10,1.0f` 不在字段差异表内但 ABI vreg 已从 10 变 11、代码已插入。建议作者在本族 note 里顺手修正，不阻塞。
- 旧根 K1–K3 的 word8 是 NOP、无 count 读、无 count arg（4 参数含两 u32），是另一族；新 S1/S2 是 P-G1 去回边 + 保留 count 读/arg。两者不要混用；旧 K1–K3 仍登记、当前 strict 绿（默认 waiver）。

---

## 7. 负例与绕过测试（实测，均在 /tmp 副本；不改仓库）

在进程内模拟登记（加 4 ELF + 4 plan）后，用 `tools/mlvenv/bin/python /tmp/kcrev/run_guard_patched.py ...` 运行 guard：

| 负例 | 结果 | 说明 |
|---|---|---|
| S1 改 word48 `MUL→ABS`（1 条操作码） | **FAIL errors=12**（SHA 不匹配、waived=0） | 改 1 个 opcode 即被 SHA 拒绝 |
| S1 word48 改未知指令 `0x8000000000000000` | **FAIL errors=13**，新增 `ISA_VMEM_UNVERIFIED x1` | SHA 与指令白名单双失败 |
| S1 word49 ADD 改为额外 `d4c/06` | **FAIL errors=14**（新增 `ISA_CTRL_FORM_UNEXPECTED` 等） | 结构/控制流失败 |
| S1 word49 ADD 改为 `d4c/02` 回边 | **FAIL errors=12**（SHA 不匹配） | 回边本身未被单列 code，但 SHA 已拒 |
| 同 basename 的 S1 副本（仅改 word48） | **FAIL errors=12** | 证实按 SHA，不是按文件名/前缀 |
| static8 word35 `1.0f→2.0f` | **FAIL errors=18** | SHA 失败 |
| static8 word63 `ADD→ABS` | **FAIL errors=18** | SHA 失败 |
| static8 word143 `NOP→d00/06` | **FAIL errors=19**，新增 `CFG_UNREACHABLE x1` | 未知控制流也拒 |
| S1 plan 把内嵌 ELF 改成 /tmp 改过的副本 | **FAIL errors=12**（内嵌 ELF 未登记） | 内嵌 ELF SHA 门禁有效 |
| S1 plan `arg=u64:1 → arg=u32:0` | **FAIL errors=1 `ABI_PARAM_SIZE`** | ABI 参数类型由 ELF 校验 |
| **S1 plan `block=512 → block=256`** | **仍 PASS（waived=12，无 findings）** | guard 不校验 plan block 与 ELF/盒几何；内嵌 ELF 已登记即放行 |
| **S1 plan `buf inp 8192 → 4096`** | **仍 PASS** | buf 尺寸与 box 绑定未被 guard 强制 |
| **S1 plan `shared=0x20000 → 0x10000`** | **仍 PASS** | 同上；`.bss=0x20000` 的 ELF 配 0x10000 plan 仍过 |
| S1 plan `arg=u64:1 → arg=u64:2` | **仍 PASS** | count 值未被使用/校验 |
| loop8 plan（若模拟登记）`arg=u64:8 → arg=u64:4` | **仍 PASS** | **严重**：loop8 的 count 决定循环次数和越界，guard 若仅凭 SHA 登记无法防止 host 传错值（更别说 plan 被改） |

**发现（必须写入 §9.48 限制文字并告知 lead）**：
1. guard 的 SHA 豁免是精确成员检查（`sha in BASELINE_ELF_SHA256` / `REVIEWED_P1_ELF_SHA256` / `BASELINE_PLAN_SHA256`），不存在 name/前缀/目录规则，所以**加入新 SHA 不会意外覆盖其他未审 ELF**；但反之，**plan 文件本身没有被“必须精确 SHA”强制**——只要它内嵌的 ELF SHA 已登记，plan 的 block/buf/shared/arg 被改后仍可能通过 guard（实测）。对 S1/S2/static8 这类静态只读探针，这不是立即的越界风险（计数/循环不变），但设备脚本应以 plan SHA 精确匹配作为门禁，或给这些族加 ELF 模板契约/字段绑定检查。
2. 对 loop8，上述缺口会变成真实安全风险（count 可改），因此**绝不能仅按 ELF SHA 登记 loop8**；保持不登记是最稳妥的。
3. `dev` 选择时应校验 plan SHA；建议 lead 在设备脚本/preflight 层同时 pin plan SHA（guard 自己的 `BASELINE_PLAN_SHA256` 只影响 waiver 理由，不会拒绝未列出的 plan）。

---

## 8. 回归测试现状与所需更新

只读运行结果（审查时）：
- `tools/test_xmnpu_guard.py`：**184 tests，0 failures**。
- `tools/test_xmnpu_preflight.py`：**65 OK**。
- `tools/test_xmnpu_p2_gemm_static.py`：**451/451 PASS**。
- `tools/test_xmnpu_p2_tmaloop_v5.py`：**277 passed, 0 failed**（其 guard 断言用 `--lax`，只断言 `device_allowed=false`/offline-only；登记后预计仍通过）。
- `tools/test_xmnpu_p2_tmaloop_v4.py`：**161 passed / 8 failed**，8 个失败为 4 个 v4 变体 ×（ELF/plan）在 `--lax` 下仍 FAIL（因 v4 已登记 `DEVICE_FAILED`：ELF errors=1、plan errors=3、waived=0），测试仍期待 lax PASS。**根因是 v4 已冻结 fail-closed，不是本次新族问题**；建议 v4 测试/author 改为期望拒绝（`ELF_DEVICE_FAILED`/`PLAN_DEVICE_FAILED`），不要为让它变绿而撤销冻结或改 guard。

集合/测试计数：
- `tools/test_xmnpu_guard.py` **没有** `len(REVIEWED_P1_ELF_SHA256)`/`len(BASELINE_*)` 计数断言，也没有对 gemm_static/v5 SHA 的断言（grep 确认），因此**加入 8 个 SHA 不会破坏现有 184 项**；无需改计数。
- 建议（非阻塞）补 guard 回归测试：断言 4 个新 ELF SHA 在 `REVIEWED_P1_ELF_SHA256`、4 个 plan SHA 在 `BASELINE_PLAN_SHA256`，严格模式 8 个目标 PASS；loop8 的 SHA 不在集合中；并保留上述 mutation 负例（至少 opcode 改动与 plan block/buf 改动的 fail-closed 行为按预期）。
- `tools/xmnpu_p2_gemm_static.py` / 其测试不调用 guard，不依赖登记；`tools/xmnpu_p2_tmaloop_v5.py` 的 meta 中 static8 `device_allowed=false` 当前应保持；等 lead 完成真机窗口后再由作者同步 meta/note（现在不要先把 `device_allowed` 改 true）。
- 登记后建议更新：`notes/xmnpu-p2-tmaloop-v5.md` 的登记状态（pending→registered/待窗口）、`tools/xmnpu_p2_tmaloop_v5.py` meta 中 static8 的 `guard_status`（如有）；并在 `notes/xmnpu-p2-gemm-static.md` 的登记建议处明确“旧根 superseded”。

回归命令（登记后）：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5.py
```

---

## 9. 最终 verdict 与给 lead 的精确建议

### 9.1 Verdict

| 目标 | Verdict | 静态依据 | 限制/下一步 |
|---|---|---|---|
| P-G1-S1 K1 ELF+plan | **可登记（device 候选，尚未真机）** | 1 行输出/512 f32；静态展开无控制流；expected 逐字节验算正确；.bss/ABI/plan 几何一致；仅 policy findings | 需按 §2.3 登记 4+4 SHA；真机首跑前先 `--allow-waiver` strict preflight；P-G1 uniform-A 广播假设仍未真机验证（本探针就是验证它） |
| P-G1-S2 K2 ELF+plan | **可登记（device 候选，尚未真机）** | 同上，2 项顺序累加；expected 正确 | 同上 |
| P-G1-S2 K4 ELF+plan | **可登记（device 候选，尚未真机），但标注新几何风险** | 4 项顺序累加；expected 正确；A box 512×5 与 10240 B 契约一致 | **5 行 A box 与 K=4 静态展开均无真机前例**；首跑建议单独窗口/先 K1/K2，再 K4；不要与 K2 同时首次验证 |
| v5 static8 ELF+plan | **可登记（线性 device 候选，尚未真机）** | 与 stock unary 逐词差异仅 1 条 movi_v + 8 条 ADD；装箱 8 行/16384 B；expected 正确；无循环/回边 | stock 的 d44 控制流骨架保留并与新 v10 初始化兼容（v10 总在 d44 分支后的必经路径上设置）；guard 只给 policy waiver，不代表同步变体已真机验证 |
| v5 loop8 ELF+plan | **拒绝登记（仅离线候选，device_allowed=false 必须保持）** | 计数循环+d02/13+d4c/02 属于未真机验证组合；count=0 死循环/下溢，count>8 越界；循环内 low=0 store-wait 等同步变体不在 stock 已验证集合 | 见 §5.2；guard 保持 fail-closed，不加入任何集合；若未来要跑，先补模板契约/count 强制/同步验证，且首跑 count=1 再逐级 |
| 旧根 gemm_static K1–K3 | **superseded，不再上真机** | 旧族 word8=NOP、无 count 读、4 参数含 u32；A box rows=K+1；已登记、当前 strict 绿 | 建议在 §9.46 加“superseded by s1/s2, device NOT RUN / do not run”，并确保设备列表不含旧族；是否从集合移除由 lead 决定（移除会让其 strict 重新 FAIL，更安全） |

### 9.2 需要 lead 修正/执行的事项（按优先级）

1. **登记（唯一必需的代码改动由 lead 做）**：把 §2.3.A 的 4 个 SHA 加入 `REVIEWED_P1_ELF_SHA256`（带描述），§2.3.B 的 4 个 plan SHA 加入 `BASELINE_PLAN_SHA256`。**不要**加入 loop8。最小零 findings 集合是 4 个 ELF SHA，plan SHA 建议一并加入。
2. **`notes/xmnpu-guard.md` 新增 §9.48（当前最高为 §9.47）**，建议标题：`### 9.48 task-xxx：P2 gemm-static outer S1/S2 与 tma_loop v5 static8 登记（2026-12-23，离线审查）`。文字须覆盖：
   - 4 个 ELF + 4 个 plan 的精确 SHA、每个文件的语义（S1/K2/K4 静态展开无回边、count 读但不用；static8 线性 stock diff=1×movi_v + 8×ABS→ADD；K4 5 行 A box 新几何）。
   - 全部 finding 为 policy（ISA_CTRL_UNVERIFIED/ISA_SYNC_UNVERIFIED），登记后 strict PASS、`--no-waiver` 仍 FAIL；preflight 必须 `--allow-waiver`。
   - 无真机窗口（device NOT RUN）；P-G1 uniform 广播 A 假设未验证；K4 5 行 box 未验证；v10=vreg11 与 stock d44 分支兼容性。
   - **限制**：guard 的 SHA 是精确匹配（无前缀）；plan 的 SHA 登记不强制未列出 plan，且 guard 不校验 plan block/buf/shared/arg 值（实测改 block/buf/shared/count 仍 PASS）——设备脚本必须另外 pin plan SHA；loop8 因 count=0 死循环/count>8 越界与新同步变体保持不登记，禁止上真机；旧根 K1–K3 标 superseded。
   - loop8 未来上真机的额外因由：count 强制 1..8（零次保护）、同步变体验证、首跑 count=1 + timeout + 持锁、server/runner 精确 SHA 校验；当前禁止。
3. **建议作者侧（不阻塞登记，但需告知）**：
   - 新族文档/§9.46 命名区分：旧根 `gemm_static_k*`（word8 NOP、无 count arg、A rows=K+1）vs 新 `gemm_static_s*`/`ProbeGemmOuterStatic*`（count read、A rows=4/5）；旧 K1–K3 标 superseded。
   - v5 说明里 d44 位置 `w106` 应为 stock `w105`（v5 才是 w106）；`stock_diff.json` 补记 movi_v 插入项的 ABI vreg 10→11。
   - v4 测试 8 项改为期望 fail-closed（不属本次登记阻塞，但影响全量测试绿）。
4. **可选但推荐**：在 `tools/test_xmnpu_guard.py` 增加新 SHA 登记与 loop8 不登记的回归；在设备 runner 侧加入 plan SHA/count 精确校验，避免上述 plan 绕过面。

### 9.3 给 lead 的一句话

**新 4 族（S1/K2/K4/static8）离线静态复核通过：无 hard findings、expected 逐字节自算一致、stock_diff 逐词属实、无控制流/越界；可按 §2.3 的 4 ELF + 4 plan 精确 SHA 登记（strict 绿）。K4 的 5 行 A box 与 static8 的 v10/d60 变体是首次真机变量，建议首跑分级。loop8 因计数循环（count=0 死循环、count>8 越界）与新同步变体，保持不登记并禁止上真机。另需注意 guard 不强制 plan 字节/字段（实测 plan 改 block/buf/shared 仍过），设备门禁需 pin plan SHA。**
