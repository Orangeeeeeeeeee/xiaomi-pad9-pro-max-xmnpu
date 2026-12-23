# xmnpu-guard 审查：P-G1-AB0 真实 A·B 静态探针（离线）

- 审查：kc-guard3（独立复核） / 2026-12-24；纯离线，不触 adb/设备。
- 对象：`artifacts/xmnpu/p2gemm_static/ab0/`，144 words / ELF 2664 B；生成器
  `tools/xmnpu_p2_gemm_ab.py`；设备门禁
  `tools/xmnpu_p2_gemm_ab_device.py`（仅 `--check/--review`，没有 run/adb 路径）；
  测试 `tools/test_xmnpu_p2_gemm_ab.py`、`tools/test_xmnpu_p2_gemm_ab_device.py`；
  guard/test：`tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`；
  作者笔记 `notes/xmnpu-p2-gemm-ab.md`。
- 结论：**离线可登记，已登记；2026-12-24 05:23 lead 单窗真机 PASS（1 attempt，无重试）**。
  没有发现离线阻断。（本审查完成时点为 device NOT RUN；后续真机结果见下方附记与本文件 §8。）
  真机只建议 lead 明确批准的**单窗 AB0**；失败即冻结、不重试。
  19 个 strict error 已逐项复核：2 个 `d4c/06` + 17 个 `d60` 变体均为此前
  S1d/S1h/S1i 已见形式的组合，没有新增未验证模式；未放宽
  `VERIFIED_SYNC`，也不为任何新形式增加 waiver。残余 device-only 风险见 §7。

## 1. 产物与 SHA（独立重算）

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf` | 2664 | `30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235` |
| `gemm_ab0_m3k2n512.xkg` | 466 | `070012066df3340af3100b14c3b7d7604b1b0991787514c34bb3625881f5e226` |
| `gemm_ab0_m3k2n512.input.bin` | 16384 | `d9a8b8d80a57e278df8962f12f7b1c101a84bcd57261ee460d79ed6684bbbb33` |
| `gemm_ab0_m3k2n512.expected.bin` | 6144 | `c49be9999e9014c81078f25b3885ee892dfa007986fded3c8b02b7e6aa04bd59` |
| `meta.json` | 20701 | `3ad4c29ffae83e3e1960aad4a8afe61d55de38c847657d4ecd7b8b4149365b68` |
| `SHA256SUMS` | 466 | `4ba7aa87d5c2d8d559ad4c887450222a21b641c19a2ba0074c7246d40d7ee7a5` |

`cd artifacts/xmnpu/p2gemm_static/ab0 && sha256sum -c SHA256SUMS` 全部 OK（5/5）。
`tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab.py --emit` 的输出与上述
ELF/plan/input/expected SHA 一致。

## 2. ELF 与逐词审计

- 文件 2664 B；`.k_text` 1152 B / 144 words；`.bss` 0x20000；ABI
  `1c0b00012026000018000000`（sreg=28, vreg=11, dsmem_units=128,
  control=0x2620, mode=0x18）；info `...07`；k_arg
  `0003020304020502`（4 参数：2×TMA u64 描述符 + 2×u32:0）；kernel
  `ProbeGemmAb0M3K2N512F32`。`.dsmem` 符号存在。
- 布局（144 words，0-based）：
  - `0..34`：stock unaryABSFloat 前缀 + A_SETUP，word8 保留 stock
    `d44/02`；`9..13` 为 `c00` 输入 TMA 描述符。
  - `35..44`：init；`word37` 为 `movi_v v4=0`（S1d 的 word37 是
    `v4=0x800`，AB0 每行在 row group 中显式装载 v4/v5）。
  - `45..107`：3 个 21 词 row group（每行 m=0..2）；每行：
    2×a00 T=4/T=5 + `sync4 low=0` + MUL/ADD，再做第二次 2×a00 +
    `sync4 low=0` + MUL/ADD，最后 a20 T=8 + `sync4 low=0x7000`。
  - `108..110`：`sync7`、`sync3`、`d4c/06`；`111..114`：stock cleanup
    （word114 为 stock `d44`）；`115..138`：stock C_SETUP；`139`：EXIT；
    `140..143`：4×NOP。
- 12×`a00` 位于 `50,51,59,60,71,72,80,81,92,93,101,102`；3×`a20`
  位于 `64,85,106`；6×MUL + 6×ADD；1×`f00`（29）/1×`f10`（136）；
  4×`c00`（9,10,115,116）。`d44` 仅 `word8`（前向 target 256/word32）
  与 `word114`（前向 target 1112/word139）；`d4c/06` 在 `34`、`110`；
  无 `d02`、`d54`、`count read/update`，无回边、无循环、无 B descriptor。
- 逐词对应：AB0 与 stock 相同 42 个位置（`0..36`、`86`、`140..143`）；
  与 S1i 相同 `0..44`（45 词）；与 S1d 相同 `0..36`、`38..44`、
  `140..143`。与 S1d/S1i 的关键差异正是声明部分：word37=0，body 从
  2×a00/1×MUL/1×ADD 扩展为 3 行 × 2 个 K 对，C box 仍 512×8，但只写 3 行。
- A 预打包：A 窗口 8 行，行 0/1 为 B(k=0/1)，行 2..7 为 A 的标量行；
  A/B/C 均为 8×512 f32 窗口（AB0 使用 8×512 f32 = 16384 B），
  box=512×8。无负 offset、无越界、无别名；A 行 0..7 均被读取使用，C 仅
  行 0..2 被写入，行 3..7 由 TMA 8 行写入未计算的 SMEM 内容，属未定义、
  不比较（meta/plan 已明确）。
- AB0 的 A 预打包布局与 K=2 累加（同一 v1 上连续两个 product pair）是
  **新的 device-only 组合**；静态上未见额外危险 opcode。

## 3. expected / compare 的独立复核

不导入作者测试或生成器的期望代码，独立用 NumPy（float32 逐 op，禁止
BLAS/FMA）计算：

```
for m in 0..2:
    a0 = A_packed.row[2+2*m][0]   # A[m,0]
    a1 = A_packed.row[3+2*m][0]   # A[m,1]
    for i in 0..511:
        p0 = f32(a0 * B.row0[i])
        p1 = f32(a1 * B.row1[i])
        y[m,i] = f32(f32(+0.0 + p0) + p1)
```

- 将 f64 matmul 结果再舍入到 f32 与顺序 f32 参考相比，有 **211/1536**
  个 lane 不同（最大 64 ULP）；因此必须使用“两次 f32 舍入、无 FMA”的
  顺序参考，而不能用 f64 matmul 代替。顺序参考对照 expected 为
  **max_abs=0**，有限、3 行互异。
  expected 6144 B 仅含 rows 0..2；row3..7 未定义。meta 明确
  `compare.rows=[0,1,2]`、`compare.bytes=6144`、`undefined_output_rows=[3..7]`。
- expected/input 均在 `artifacts/xmnpu/p2gemm_static/ab0/`；输出 buffer 仍为
  16384 B，gate/窗口只允许比较 `out[0:6144]`。
- 该语义与作者 `notes/xmnpu-p2-gemm-ab.md` §2.2/§3 的说明一致；只有 3 行
  是定义输出，不存在“只比 row0 掩盖 rows1..2”的问题（rows 0..2 全部比较）。

## 4. guard strict 19 errors 的处理

登记前独立运行（ELF 与 plan 均为 policy-only）：

```
== ELF ... : FAIL (strict=True errors=19 warnings=0 infos=1 waived=0) ==
  2× ISA_CTRL_UNVERIFIED  d4c/06 @0x110
  17× ISA_SYNC_UNVERIFIED @0x70
== PLAN ... : FAIL (strict=True errors=19 warnings=0 infos=0 waived=0) ==
```

- 17 个 `d60` 变体（b4,reg,low,b5l）：
  `(0,0,0,3)×2`、`(1,0,0,4)×6`、`(1,0,0,7)×2`、
  `(1,0,28672,4)×3`、`(2,0,0,1)×2`、`(2,0,0,3)×2`。
  这些变体全部是 S1i 24 个 d60 变体的子集，且已在 S1d/S1h/S1c 的
  known-unverified corpus 中；没有 `ISA_SYNC_UNKNOWN_VARIANT`，没有
  新增 b4/reg/low/b5l 形式。
- `VERIFIED_SYNC` 没有改动（仍只包含已验证形式）；登记只把 AB0 加入
  既有 reviewed 集合，使这些 policy finding 变为 waived，不把任何
  未验证形式提升为 verified。`--no-waiver` 仍为 errors=19，说明不是
  用 waiver 掩藏新形式。
- 登记后：
  - ELF: `PASS (strict=True errors=0 warnings=19 infos=1 waived=19)`；
  - plan: `PASS (strict=True errors=0 warnings=0 infos=0 waived=19)`，
    no-waiver 均仍 FAIL 19。
- 2×`d4c/06` 属 stock 形态（S1i 同样存在），不是 AB0 新增控制流。

## 5. plan / meta / 设备门禁复核

- plan 466 B：3 个非注释行（2 buffer + 1 node）；`buf a 16384 zero`、
  `buf c 16384 zero`；节点为
  `arg=tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1`
  `arg=tma:c:3:1:512,8,1:512,8,1,1:512,8,1,1`
  `arg=u32:0 arg=u32:0`；`block=512 dispatch=1 traversal=0 shared=0x20000`。
  没有 u64 count；没有 `tma:b`。
- 节点/生产脚本逐字生成同一 plan；meta 的 `template=gemm_probe_ab0_f32`、
  `geometry`、`compare`、`abi`、`contract` 与 ABI/k_arg/box/compare 一致。
- `tools/xmnpu_p2_gemm_ab_device.py`（独立读代码复核）：
  - 仅提供 `--check`/`--review`/`--skip-guard`；**没有 adb、push、run 路径**。
  - `PINNED` 固定 6 个 SHA（ELF/plan/input/expected/meta/SHA256SUMS）；
    `DENY_S1I` 拒绝旧 S1i 的 4 个 SHA；还做 SHA256SUMS 自检、生成器重建
    逐字节比较、ELF/ABI/arg/dsmem、plan 词表、meta compare/output/
    device_verified 检查。
  - 默认 `--check` 调用只看 guard strict summary，要求 rc=0 且
    `PASS (strict=True errors=0`；`--skip-guard` 不会宣称 guard/window
    readiness。没有“run 一次/重试”的代码路径。
- 结论：门禁只会检查 AB0 这一个 pin 集合；不能用它运行 S1d–S1g、S1b
  或未登记 variant（没有 variant 参数），旧 SHA 被 DENY；`--check` 现在是
  **PASS / rc=0**。

## 6. guard 登记与硬不变量（本次修改）

- 精确 SHA：
  - `REVIEWED_P1_ELF_SHA256`（`tools/xmnpu_guard.py:820`）
    `30b9ed37…`；
  - `BASELINE_PLAN_SHA256`（`:1440`）`07001206…`；
  - 未加入 `DEVICE_FAILED`/冻结集合；S1i/旧 S1x 冻结表未动。
- 模板契约 `gemm_probe_ab0_f32`（`:4319`）与精确 SHA 映射（`:4409`）：
  `AB0_CONTRACT/KERNEL/ELF_SHA256/PLAN_SHA256/ABI/INFO/ARG/WORDS=144/
  COMPARE_BYTES=6144`（`:7061`）；`_ab0_expected_words()` 精确重建 144 词；
  `_tp_check_gemm_ab0()`（`:7146`）校验 name/ABI/info/arg、精确词表、
  a00 位置、a20 仅 64/85/106（仅 3 行写回）。
- plan 硬不变量 `_ab0_plan_node_check()`（`:9917`）：4 args（2 TMA +
  2×u32:0）、TMA f32 gid 0/1、P1/P2/P3 512×8×1、A/C 不同 buffer 且
  ≥16384、launch block 512/1/1、dispatch/grid 1/1/1、traversal=0、
  shared=0x20000；`validate_plan` hook（`:10826`）还检查精确 AB0 plan SHA。
  `PLAN_GEMM_AB0_ARGS/TMA/U32/BUFFER/LAUNCH/SHA` 已加入
  `NONWAIVABLE_CODES`（`:1638..1646`），plan-SHA waiver 不会掩盖这些错误。
- 未改动 `VERIFIED_SYNC`/既有 ISA 白名单；未改变 S1i/其他旧变体的模板
  契约。`notes/xmnpu-guard.md` 新增 §9.62。

## 7. 测试与回归证据

| 命令 | 结果 |
|---|---|
| `test_xmnpu_guard.py` | **192/192 PASS**（新增 AB0 类 4 个用例，含注册/负词/旧 SHA/plan 硬门） |
| `test_xmnpu_preflight.py` | **65/65 PASS** |
| `test_xmnpu_p2_gemm_ab.py` | **250/250 PASS** |
| `test_xmnpu_p2_gemm_ab_device.py` | **66/66 PASS** |
| `test_xmnpu_p2_gemm_static.py` | **1145/1145 PASS**（S1i 不回归） |
| `test_xmnpu_p2_gemm_static_device.py` | **74/74 PASS** |
| `test_xmnpu_guard_gemm_v5_registry.py` | **7/7 PASS** |
| `xmnpu_p2_gemm_ab_device.py --check` | **AB0 GATE: PASS，rc=0**（不 skip guard；无 adb） |
| `xmnpu_p2_gemm_static_device.py --check --variant s1i` | **LOCAL CHECK PASS，rc=0** |

- 负例覆盖（新增 `TestGemmStaticAb0Policy`）：word8/d44、word37、word35、
  三个 a20 行写回、marker、cleanup d44、EXIT、截断、多词、meta arg、
  kernel 名，以及 plan SHA/短参数/多参数/TMA box/u32 值/小 buffer/
  launch block/shared；全部必须 `TEMPLATE_*` 或 `PLAN_GEMM_AB0_*` 硬失败。
- 旧 SHA 隔离：S1i/S1d/static8 的 ELF SHA 不被映射为 AB0 contract；
  AB0 plan 不是旧冻结 plan；未触碰 frozen 表。

## 8. 窗口前置、判读与失败冻结

- 本次只完成离线审查，**device NOT RUN**；我没有触 adb/设备/runner，
  也未 commit。
- 建议 lead 只批准一次 **AB0 单窗**（不与 S1i/其他窗口并行）：
  1. 窗口前重跑
     `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_device.py --check`
     必须 `AB0 GATE: PASS` 且 rc=0（不能 `--skip-guard`）；确认 guard
     strict 无新增 error。
  2. 持 `.devlock`、单次、timeout 30、执行前 health/root 检查；运行器/
     远端操作由已批准的真机流程负责（本审查不触设备）。
  3. 只比较 `out[0:6144]`（rows 0..2）；`out[6144:16384]` 为 C rows
     3..7 未定义，禁止比较；期望 SHA
     `c49be9999e9014c81078f25b3885ee892dfa007986fded3c8b02b7e6aa04bd59`。
  4. 成功判读：runner rc=0、out 前 6144 B 与 expected 逐字节相同、
     health/清理正常、attempts=1/无 retry。
  5. **任何失败立即冻结 AB0 ELF/plan（及证据）**，不重试、不切换到
     S1d–S1g 或变体；保留 evidence 的离线分析。
- 残留风险（不阻断离线审查，但属 device-only）：
  - K=2 同一 v1 累加、2 个 product pair 的 T=4/T=5 数据路径；
  - A 预打包 row0..7 的 B/A 语义、T=4/T=5 的窗口解释；
  - 17 个 d60 变体 + 2 个 d4c/06 均未在 AB0 自身组合上真机验证；
  - C TMA box 为 8 行而只写 3 行，rows 3..7 是未定义数据；窗口/比较
    代码必须坚持 6144 B 范围，否则会把未定义数据当作错误。
  这些风险由单窗结果裁决；若 FAIL，按上述冻结。
- 备注：`validate_template_policy_elf` 仍只走既有 TileIR 分支（S1i 同名
  残余），AB0 当前依靠精确 ELF SHA 映射、`validate_template_elf` 与 plan
  精确 SHA/硬门守门；本次不改变既有 policy 行为。

## 9. 真机单窗回填（lead，2026-12-24 05:23:43）

- lead 先复核 kc-guard3 登记与回归（guard 192/192、preflight 65/65、AB0
  250/250、AB0 device 66/66、gemm static 1145/1145、gemm static device 74/74、
  registry 7/7；`xmnpu_p2_gemm_ab_device.py --check` 不 skip-guard PASS），再以
  lead 批准的唯一窗口运行新增 `tools/xmnpu_p2_gemm_ab_run.py --run --confirm-window`
  （host preflight→health→push→`.devlock` flock/timeout 30→单次 runner→pull/compare→
  health after/cleanup；无重试、不变体切换）。新增 runner 测试 `test_xmnpu_p2_gemm_ab_run.py`
  6/6 PASS；`--check` 为 `AB0 RUN PRECHECK: PASS`。
- 证据 `artifacts/xmnpu/p2gemm_static/evidence_ab0_20261224_052343/`：attempts=1、
  runner rc=0（0.347 ms instantiate；LaunchGraphAsync/StreamSync/DeviceSync 全 0；
  1.109 ms graph launch，1 iter），out_bytes=16384，`out[0:6144]`
  sha `c49be999…` == expected，full out sha `fae179aa…`；health 前后 ok、boot_id
  `26dedf3e-…` 未变、uid=0、remote 清理 ok。AB0 产物/注册 SHA 未改动。
- 结论：§8 的 device-only 风险组合（K=2 同一 v1 两对 `a00 T=4/T=5` + MUL/ADD、a20 T=8 只写
  rows0..2、4 参数 ABI/stock 同步）已由真机单窗验证；rows3..7 仍未定义且未比较。
  AB0 未冻结、不重试；后续 AB1a/AB1b 与非 AB0 组合按独立候选/审查推进。
