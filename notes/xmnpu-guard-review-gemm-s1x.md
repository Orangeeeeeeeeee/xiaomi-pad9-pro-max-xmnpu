# P-G1-S1d–S1g 独立安全审查（kc-guard3）

日期：2026-12-23（纯离线；未触设备/adb、未改 `tools/xmnpu_guard.py`、未登记、未 commit）
审查对象：`artifacts/xmnpu/p2gemm_static/s1d..s1g/` 四组 GEMM 数据体根因探针；生成器
`tools/xmnpu_p2_gemm_static.py`、静态测试 `tools/test_xmnpu_p2_gemm_static.py`、设备脚本
`tools/xmnpu_p2_gemm_static_device.py`、设备测试 `tools/test_xmnpu_p2_gemm_static_device.py`、
说明 `notes/xmnpu-p2-gemm-static.md` §15。

## 0. 结论摘要

- **四组 ELF/plan 均无 hard finding，只有 policy-only**：S1d/S1e strict errors=12（2×
  `ISA_CTRL_UNVERIFIED` d4c/06 + 10× `ISA_SYNC_UNVERIFIED` d60），S1f/S1g errors=18（2×
  d4c/06 + 16× d60）。逐词单变量、ABI/info/k_arg、plan、expected 均复核通过。
- **登记建议：四组均可登记（device NOT RUN）**，加入 `REVIEWED_P1_ELF_SHA256` 与
  `BASELINE_PLAN_SHA256`；不加入 `DEVICE_FAILED_*`，loop8/S1b 不变。S1d/S1e 是互斥假设，
  登记不等于批准窗口；S1f/S1g 独立。
- **阻断项（测试门，不是 ELF/plan 静态安全）**：`tools/test_xmnpu_p2_gemm_static_device.py`
  第 1133 行 `if __name__ == "__main__": unittest.main()` 之后还有 4 个 S1x 测试方法
  （1136–1199 行），因此当前 **68/68 并未执行** `test_s1x_frozen_table_not_extended`、
  `test_s1d_run_success_row0_compare`、`test_s1g_run_success_full_compare`、
  `test_s1x_run_once_preflight_failure_raises`。把 main guard 移到文件末尾的临时副本实测
  **72/72 PASS**；仓库文件需由作者修复后再宣称 68/68 覆盖完整。**窗口 go 建议先修此测试门**。
- 设备脚本 pin/FROZEN 门、`--check`、`--run` 单次/持锁/timeout/健康/清理/不重试逻辑复核
  通过；`--check s1d..s1g` 当前仅因未登记 guard strict 失败，pins/meta/plan 均通过。
- 未触设备；未执行 `--run`；未改 guard/现有 notes/代码。

## 1. 产物与重算 SHA-256

四目录各 6 个文件（ELF、plan、input、expected、meta.json、SHA256SUMS）；`sha256sum -c
SHA256SUMS` 全部 OK。以下为独立重算值：

| variant | ELF SHA-256 | plan SHA-256 | meta SHA-256 |
|---|---|---|---|
| s1d | `60fba30d6ee38ece3d16eeb4ec7a859c22f3b34453e3c29b3bb0816e50c0fe66` | `59ce896016da9b3475f8ed63b9edf21f2044d07296683d2c180125db935b2c5f` | `810da3cffb5dbb56fc8acbc44582a5018fb199d8ac0d21c96175d2bedc5e4759` |
| s1e | `bfa138b5d28806f4e325a6ec43369d98332972ba6c8e17a3558e5339ab816061` | `68400c3bf967a5e3faf900709caaacd8b7878bd8d536830ad21926bed1f6c775` | `3b507b1affec7d54e336f45caf453cc574194272f91eaabb403cf13488083bdf` |
| s1f | `cecfef5a7fb6e3d8c13322b1f93ef3755cce7e47211558a6b74dfcf31399f777` | `4f45f79fbd42ad63354e6230875008bd819c155f73a0ac1fffa47670b979104e` | `e07d0b4abfe1dabae7b563ab1c438d350c6af1362e1a8bce37af5786ffd598ff` |
| s1g | `517223eddb6fefe1f6e847799cbb20a8b023611e0f838a68b7edf53e27695881` | `17513d04e29046989618e98070a20d24acf6c99cabc784f894c0b7d5f0ba8a74` | `c994ace465ccba88299d3b0709e4798baa91e66b20652c605bd368a69a354358` |

| variant | input SHA-256 | expected SHA-256 | SHA256SUMS SHA-256 |
|---|---|---|---|
| s1d | `a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130` | `6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181` | `41401298ba005513ba20c97e774fa5dc997b565a795d5bba57f49637e768e017` |
| s1e | `a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130` | `6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181` | `e802fecb9e8e61c070d3e5ff1140d863965c01a654ee968ae0ac3a1d8ba3e230` |
| s1f | `927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c` | `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f` | `37115ebc9c1939e9cf16b5003762d666be0a1276b971acb4bea019bc92471eff` |
| s1g | `927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c` | `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f` | `1693eeb9e78756208b1e8cb6e7b488a576bec60437f8fde49138da207561341a` |

文件大小：s1d ELF 2680 B / plan 471 B / expected 2048 B；s1e ELF 2704 B / plan 482 B /
expected 2048 B；s1f ELF 2704 B / plan 471 B / expected 16384 B；s1g ELF 3264 B / plan 485 B /
expected 16384 B；四组 input 均 16384 B、output 均 16384 B。

## 2. 独立逐词/结构复核

### 2.1 逐词 diff（独立解析 `.k_text`，非照抄作者结论）

| variant | 基准 | 唯一变更 | 词数 | 结论 |
|---|---|---|---:|---|
| s1d | S1c_c 144 词 | word47 `0xd600040100007000`→`0xd600040100000000`（d60/01 b5l=4 low 0x7000→0） | 144 | 仅此一词；word51 仍 `0xd600040100007000` |
| s1e | S1c_c 144 词 | word47→`0xd600040100001000`（low→0x1000） | 144 | 仅此一词；word51 不变 |
| s1f | v5 static8 144 词 | word8 `0xd44f7f0200000017`→`0x0000000000000000`（NOP） | 144 | 仅此一词；4 参数/plan 不变 |
| s1g | v5 static8 144 词 | word35 插入 `0xd02faf1300006004`（count read），原 35..143 后移，145 词补 NOP 到 160 | 160 | prefix 0..34 同 static8；36..144=static8[35:144]；145..159 NOP；EXIT@132 |

- s1d/s1e 与 S1c_c 的 ABI/info/k_arg 一致：ABI `1c0b00012026000018000000`（sreg28/vreg11/
  dsmem128）、info `000000000000000007000000`、k_arg `0003020304020502`（4 参数，slot
  0/2/4/5）、`.bss=0x20000`、`.dsmem` symbol 存在。s1f/s1g 同 ABI/k_arg。
- 四组均无 `d4c/02`、`d54/02`、`d02/13 0xC004`、`d00/06`、`d4c/0d`、`d4c/0f`；无回边/循环。
  s1d/s1e 的 d44 在 word8→256、word58→664；s1f 的 d44 在 word106→1048；s1g 的 d44 在
  word8→256、word107→1056。所有 d44 都是前向条件分支；word7 置 s247=6，故 word8 分支不跳；
  s1f 的 word8 已 NOP；s1g 的 word107 分支不跳，顺序执行 C_SETUP 后 EXIT@132。
- s1g 的 count read 在 marker34 之后、A_SETUP 之后；写 s250，后续无 s250 读取；4 参数
  slot4/5 为 u32:0，读 8B=0；不依赖 count 值。s1g 的 160 词尾部 NOP 不可达，EXIT 合法。
- s1f 的 word8 NOP 语义安全：static8 word8 是 d44/02，条件为 s247==0 才跳；word7 置
  s247=6，故该分支本来就不执行；NOP 等价。s1f 仍保留 word106 的 d44 前向分支。

### 2.2 plan / 几何 / 越界

四组 plan 均 3 条非注释行（2 buf + 1 node）：buf `a`/`c` 各 16384 B zero；单 node；两个
TMA 描述符 `512,8,1`（A/C box 512×8）；`arg=u32:0 arg=u32:0`；`block=512 dispatch=1
traversal=0 shared=0x20000`；ELF/kernel 名与 meta 一致。s1d/s1e 输出 buffer 16384 B，C box
写 8 行；只比较 row0 2048 B，rows1..7 为未写 SMEM 的未定义残留（meta/plan 已声明）。s1f/s1g
全 8 行、比较 16384 B。四组均无越界：A/C buffer 16384 B 覆盖 512×8 f32；s1g 的 `.k_text`
160 词（1280 B）在 ELF 内对齐，`.bss` 0x20000 不变。

### 2.3 expected 独立验算

用独立 numpy（未 import 作者测试的 expected 生成器）重算：

- s1d/s1e：`prod = rn(x[0]*x[1])`，`out[0] = rn(0.0 + prod)`；row0 全常量 -1.5，row1
  lanes 0/1/2 = -0.0/1e20/2.0；只比较 row0 2048 B。与 expected 逐字节一致；全部有限。
- s1f/s1g：`y[r,i] = rn(x[r,i] + 1.0f)`，8 行全量 16384 B；与 expected 逐字节一致；全部
  有限。s1f/s1g 的 input/expected 与 v5 static8 相同；s1d/s1e 与 S1c_c/S1b 相同。

## 3. Guard 审查

### 3.1 未登记 strict / no-waiver

| variant | ELF strict | plan strict | 分类 |
|---|---|---|---|
| s1d | FAIL errors=12 warnings=0 infos=1 waived=0 | FAIL errors=12 | 2× `ISA_CTRL_UNVERIFIED` d4c/06 @0x110；10× `ISA_SYNC_UNVERIFIED` d60 @0x70 |
| s1e | 同上 | 同上 | 同上 |
| s1f | FAIL errors=18 warnings=0 infos=1 waived=0 | FAIL errors=18 | 2× d4c/06；16× d60 |
| s1g | 同上 | 同上 | 同上 |

- 全部为 policy-only，无 hard error；无 `ISA_UNKNOWN_OP`、`ISA_VMEM_UNVERIFIED` 等。
- d60 计数是 ELF 中全部 d60 词：s1d/s1e 10 个（含 word47 d60/01 b5l=4 low=0/0x1000 与
  word51 low=0x7000，以及 d60/02 等），s1f/s1g 16 个；guard 输出按首条显示 b4=0x2，但计数
  包含全部未验证 d60 变体。`--no-waiver` 与 strict 同。
- 设备脚本 `--check --variant s1d..s1g` 当前均 rc=1，且**仅**因 guard strict 未 PASS；PIN
  行、meta/plan/template 检查均通过，无 frozen 命中。

### 3.2 登记模拟与负例

在内存中把四组 ELF/plan SHA 加入 `REVIEWED_P1_ELF_SHA256`/`BASELINE_PLAN_SHA256` 并清缓存后：

- ELF strict：四组均 PASS（errors=0，warnings=2，waived=12/12/18/18）；`--no-waiver` 仍
  FAIL（errors=2 条 finding 记录，对应 12/18 计数）。
- plan strict：四组均 PASS（waived=12/12/18/18）；plan `--no-waiver` 仍 FAIL（2 条记录）。
- 负例（未登记新 SHA 的变异 ELF 直接校验均 FAIL）：s1f word8 恢复 d44、s1g word35 改 NOP、
  s1d word47 low 改回 0x7000、s1f word48 插未知指令，分别得到 policy/hard 失败；其中未知
  指令新增 `ISA_UNKNOWN_OP`/`ISA_VMEM_UNVERIFIED`。
- **guard 残余风险（已知，非本次阻断）**：plan SHA 的 waiver 可掩盖未登记 ELF 的 policy
  findings；实测“已登记 plan + 变异 ELF（同文件名）”可 PASS。plan 参数数/类型变异（u64:1）
  会被 `ABI_ARG_COUNT_SHORT`/`ABI_PARAM_SIZE` 拒绝；但 box 4 行、buf 8192、shared 0x10000
  等几何变异 guard 不拒绝。设备脚本独立 pin ELF/plan/input/expected/meta SHA 并校验
  generator/plan/meta，故窗口安全依赖设备脚本的 pin 门，而不是仅靠 guard 登记。

## 4. 设备脚本 / 测试复核

- `tools/xmnpu_p2_gemm_static_device.py`：11 variant；S1d–S1g 已 pin ELF/plan/input/
  expected/meta SHA、plan 绑定、meta/template、几何/compare；`FROZEN_DEVICE_FAILED_SHA256`
  仍只含 S1/K2/K4/S1b/S1c_b/S1c_c，不含 S1d–S1g。`--check` 纯主机；`--run` 需
  `--confirm-window` 且单 variant，先 preflight，失败不触 adb；`run_once` 单次、flock、
  timeout 30、健康/清理/不重试；compare 用 `got[:compare_bytes]` 且要求完整 output_bytes。
- 实测：`--check s1d..s1g` 均仅 guard strict 失败；`--run` 未执行（未触设备）。
- **阻断测试缺陷**：`tools/test_xmnpu_p2_gemm_static_device.py:1133` 的
  `if __name__ == "__main__": unittest.main()` 位于 4 个 S1x 测试之前（1136–1199 行），
  导致这些方法既不属于 `S1xDeviceTests` 也不会被执行；当前 68/68 不含它们。临时副本把
  main guard 移到文件末尾后 **72/72 PASS**（含 frozen 表、s1d row0 compare、s1g full
  compare、run_once preflight 失败）。请作者修复并重跑；修复前不能以 68/68 宣称 S1x
  run-success/frozen 测试已覆盖。
- 其他测试：`tools/test_xmnpu_p2_gemm_static.py` **947/947 PASS**；
  `tools/test_xmnpu_guard.py` **184/184 PASS**；`tools/test_xmnpu_preflight.py` **65/65
  PASS**；设备测试当前 **68/68 PASS**（但上述 4 个 S1x 测试未执行）。

## 5. 逐项 verdict

| variant | verdict | guard findings | 风险/说明 |
|---|---|---|---|
| s1d | **可登记（device NOT RUN）** | 12 policy-only（2 d4c/06 + 10 d60） | 单变量 H1（load-wait low 0x7000→0）；只比 row0，rows1..7 未定义；S1c_c 骨架；中风险 |
| s1e | **可登记（device NOT RUN）** | 12 policy-only | 单变量 H1 备选（low→0x1000）；与 s1d 互斥；仅 s1d FAIL 且 lead 批准后再跑；中风险 |
| s1f | **可登记（device NOT RUN）** | 18 policy-only（2 d4c/06 + 16 d60） | static8 仅 word8 d44→NOP；s247=6 分支本不执行；全 8 行比较；低风险 |
| s1g | **可登记（device NOT RUN）** | 18 policy-only | static8 插入 count read 于 A_SETUP 后；160 词/EXIT 132/NOP 对齐；s250 未使用；全 8 行；低-中风险 |
| 设备测试文件 | **需修改（窗口前阻断）** | — | 4 个 S1x 测试在 main guard 之后未执行；修复后 72/72；不影响 ELF/plan 静态结论 |

**总建议**：四组 ELF/plan **登记 GO**；设备窗口 **NO-GO until 测试文件修复并重跑**；修复后
按第 6 节顺序执行，每窗失败即冻结、不重试。

## 6. 登记清单与窗口建议

### 6.1 建议 lead 加入 guard 的 SHA 对

- `REVIEWED_P1_ELF_SHA256`（`tools/xmnpu_guard.py:726`）加四个 ELF：
  - s1d `60fba30d6ee38ece3d16eeb4ec7a859c22f3b34453e3c29b3bb0816e50c0fe66`
  - s1e `bfa138b5d28806f4e325a6ec43369d98332972ba6c8e17a3558e5339ab816061`
  - s1f `cecfef5a7fb6e3d8c13322b1f93ef3755cce7e47211558a6b74dfcf31399f777`
  - s1g `517223eddb6fefe1f6e847799cbb20a8b023611e0f838a68b7edf53e27695881`
- `BASELINE_PLAN_SHA256`（`tools/xmnpu_guard.py:1335`）加四个 plan：
  - s1d `59ce896016da9b3475f8ed63b9edf21f2044d07296683d2c180125db935b2c5f`
  - s1e `68400c3bf967a5e3faf900709caaacd8b7878bd8d536830ad21926bed1f6c775`
  - s1f `4f45f79fbd42ad63354e6230875008bd819c155f73a0ac1fffa47670b979104e`
  - s1g `17513d04e29046989618e98070a20d24acf6c99cabc784f894c0b7d5f0ba8a74`
- 不加入 `DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256`；loop8/S1b 不变。
  `BASELINE_ELF_SHA256` 已包含 `REVIEWED_P1_ELF_SHA256` 的并集（`tools/xmnpu_guard.py:1312`），
  无需重复加。注释建议写明：`device NOT RUN; policy-only; S1d/S1e mutually exclusive;
  S1f/S1g full-row; review notes/xmnpu-guard-review-gemm-s1x.md`。

### 6.2 推荐窗口顺序

建议：**s1d →（仅当 s1d FAIL 且 lead 批准）s1e → s1f → s1g**。理由：s1d 是当前首选根因
H1 的直接单变量对照；s1e 是互斥备选，只在 s1d FAIL 后考虑；s1f/s1g 独立，且用 device-PASS
static8 骨架、全 8 行比较，风险较低。若 lead 以设备风险最小化为先，可把 s1f/s1g 提前，但
e 仍只在 d FAIL 后、且一次只跑一个 variant。每窗失败立即冻结、不重试、不换 variant 续跑。

### 6.3 成功/失败判读

- s1d/s1e：runner rc=0；输出 16384 B；row0 2048 B SHA == `6d7cef74…`；health before/after
  boot_id 不变、uptime 单调、uid=0；cleanup OK；attempts=1/retry=false；无残留 → PASS。
  否则 FAIL。
- s1f/s1g：runner rc=0；输出 16384 B；全量 SHA == `06d97fbc…`；health/cleanup/attempts
  同上 → PASS。否则 FAIL。
- 判读：s1d PASS → H1 支持（load-wait low 0x7000 不匹配）；s1d FAIL、s1e PASS → low=0x1000
  可行；s1d/s1e 均 FAIL → H1 削弱。s1f PASS → d44 移除无害；s1f FAIL → d44/word8 分支单独
  必需；s1g PASS → A_SETUP 后 count read 无害；s1g FAIL → count read 位置/副作用有害。
- 任何 FAIL：归档 evidence，lead 把 ELF/plan 移入 `DEVICE_FAILED_*`、从
  `REVIEWED`/`BASELINE` 移除，更新 notes；不重试、不换 variant 续跑。

## 7. 残留/device-only 风险

- s1d/s1e 只比较 row0；rows1..7 是 C box 8 行从**未写 SMEM** 写出的未定义残留，不能作为
  正确性判据；若 row0 PASS 但 rows1..7 有异常，本窗口不会判失败。s1f/s1g 全 8 行比较，无此
  盲区。
- s1d/s1e 仍共用 S1c_c 的 2×a00/MUL/ADD/单个 a20 数据体；若 FAIL，需结合 s1e/s1f/s1g 判读。
- s1g 160 词尾部 NOP 不可达、EXIT@132；分支目标已核对；若硬件对 NOP/对齐有额外要求，属
  device-only 风险。s1f 的 d44→NOP 依赖 s247=6 使原分支不执行；若硬件分支语义与文档不符，
  属 device-only 风险。
- guard 的 plan-SHA waiver 可掩盖未登记 ELF policy findings；box/buf/shared 几何变异 guard
  不拒绝。设备脚本独立 pin 全部 SHA 并校验 generator/plan/meta，窗口必须使用该脚本，不能
  仅凭 guard 登记放行。
- 本次未触设备；所有 device 结论均为离线静态审查。

## 8. 复现命令与证据

```bash
# 产物 SHA
for v in d e f g; do (cd artifacts/xmnpu/p2gemm_static/s1$v && sha256sum -c SHA256SUMS); done

# guard 未登记 strict / no-waiver
for v in d e f g; do
  tools/mlvenv/bin/python tools/xmnpu_guard.py elf artifacts/xmnpu/p2gemm_static/s1$v/*.elf --no-waiver
  tools/mlvenv/bin/python tools/xmnpu_guard.py plan artifacts/xmnpu/p2gemm_static/s1$v/*.xkg --no-waiver
done

# 设备脚本纯主机检查（不触 adb）
for v in d e f g; do
  tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1$v
done

# 测试
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py          # 947/947
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static_device.py   # 68/68（4 个 S1x 测试未执行）
tools/mlvenv/bin/python tools/test_xmnpu_guard.py                   # 184/184
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py               # 65/65
```

独立验证脚本（一次性，未入库）：`/tmp/kcrev_s1x/verify.py`（逐词/ABI/plan/expected）、
`/tmp/kcrev_s1x/guard_neg.py`（登记模拟/负例）、`/tmp/kcrev_s1x/guard_planmut.py`（plan
变异）、`/tmp/kcrev_s1x/test_device_fixed.py`（main guard 移到末尾的测试副本，72/72）。
