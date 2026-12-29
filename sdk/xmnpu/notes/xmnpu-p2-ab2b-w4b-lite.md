# P2-AB2b-W4bLite 实现笔记（dispatch=2, K=2, B box rows=2；离线/主机）

> 状态：**离线实现 + 主机测试通过；device NOT RUN，`device_verified=false`**。单窗需 lead 单独批准，
> 本轮未触设备、未 push。设计依据：`notes/xmnpu-p2-ab2b-w4b-design.md`、`notes/xmnpu-p2-ab2b-w4a.md`、
> beam 全解方案 `523a091`（P0-D）。新合同独立于 W2/W3/W4a 冻结 ELF 合同；旧 SHA/waiver 零改动。

## 1. 目标与判别假设（P0-D W4b-lite）

AB2b-B8 几何（A/C box rows=1、tensor rows=8；B tensor rows=8、box rows=2）+ `dispatch=2` + `K=2`：
block `d=0` 读 A 行 0、B 行 0,1、写 C 行 0；block `d=1` 读 A 行 1、B 行 1,2、写 C 行 1。
用同一组输入区分：

| # | 机制 | 偏离 H1 的假设名（oracle 行对精确匹配） |
|---|------|----------------------------------------|
| 1 | 偏移施加位置 / dispatch=2 行偏移 | `a_off0,a_off2,b_off0,b_off2,vmem_fixed_tma,dbl_tma_vmem` |
| 2 | K=2 累加顺序与 A/B K 步长 | `order_swapped,b_kstride0,a_k1_reload,a_k0_reload,k_only_k0` |
| 3 | FMA 与两步舍入、非零初值 | `fma1,fma0,fma01,single,zero_init` |
| 4 | C 行偏移（block1 覆盖/越界） | `c_off0,c_off2` |

**H1 公式**（每条 lane 独立；`rn_f32` 逐步舍入，无 FMA；累加器初值 `+1.0f`）：
`C[d,i] = rn_f32( rn_f32( 1.0 + rn_f32(A[d,0]*B[d,i]) ) + rn_f32(A[d,1]*B[d+1,i]) )`，
先 k=0 后 k=1，两步分别舍入；`C` 行 0/1 对应 block 0/1。

## 2. 新内核 / 新 ELF（不复用冻结 ELF）

- 生成器 `tools/xmnpu_p2_tma_probe_w4b_lite.py`；模块 `probe_p2_ab2b_w4b_lite.mida`；
  内核 `ProbeAb2bW4bLiteD2K2N512F32`；ELF `probe_ProbeAb2bW4bLiteD2K2N512F32_9bda4e7d3d.elf`
  （2696 B，sha256 `9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40`）。
- 128 词 = 55 前缀（stock DemoAdd 前缀 + W4a 的 A/B/C 窗口/f00/f10 词）+ **24 词 body** + 44 后缀 + 5 NOP。
- 相对 W4a/W2（K=1，16 词 body）：body 增为两轮 8 词：`movi_v(v9,4k)+a00(T=9) A[d,k]`、
  `movi_v(v2,0x8000+0x800k)+B_CFG` 读 B 向量行 k、`SYNC4_LOW0`、`MUL`、`ADD`；首词
  `movi_v(v1,1.0f)` 作为非零累加初值；5 词 C store 不变；suffix 位置整体后移 8
  （exit 100→108，C 窗口/f10 97/98→105/106）。`f00/f10`、C box/tensor、窗口均未改未解码字段。
- 新 ELF 独立合同：`tma_probe_ab2b_w4b_lite_f32`（waived=12 = 2× d4c/06 + 10× d60；`--no-waiver`
  仍为 `FAIL errors=12`），已登记 `REVIEWED_P1_ELF_SHA256`、`TEMPLATE_ELF_CONTRACTS`、
  `TEMPLATE_CONTRACTS`、`NONWAIVABLE_CODES`；旧合同/SHA/waiver 未动。

## 3. Plan / TMA 几何（只沿用已知安全值）

- plan `tma_ab2b_w4b_lite_d2k2n512.xkg`（1012 B，sha256 `258df66f…fd293`）；
  `buf ab 32768 zero`；`subbuf a ab 0 16384`；`subbuf b ab 16384 16384`；`buf c 16384 zero`。
- TMA：`a`（gid0）`512,1,1:512,8,1,1:512,1,1,1`；`b`（gid1）`512,8,1:512,8,1,1:512,2,1,1`
  （P1/P2=tensor rows 8，P3=box rows 2 → box 0x1000 B）；`c`（gid2）`512,1,1:512,8,1,1:512,1,1,1`；
  3×`u32:0`。窗口 A `[0,0x800)`、C `[0x4000,0x4800)`、B `[0x8000,0x9000)`（B 与 C 不重叠、在
  shared `0x20000` 内；B 最大消费行 H1=2<8）。`block=512 dispatch=2 traversal=0 shared=0x20000`。
- 只比较 `out[0:4096]`（C 行 0,1 各 2048 B）；完整 C 缓冲 16384 B 只校验长度；行 2..7 未定义。

## 4. 哨兵输入与 oracle

- A `[8][512]`：`A[d,0]=f32(1+(d+1)*0.1234567)`，`A[d,1]=f32(1+(d+1)*0.2345678+2^-21)`，其余 `+0.0f`。
- B `[8][512]`：lane0=`1.0`；lane1=`2^(r-3)`；lane2..5=主舍入哨兵列（`W4B_B_MASTER_LANES`）；
  lane6=`r+2`；lane7=`-(r+2)`；lane i≥8 = `f32(((r*131+i*17)%509+1)/37)`。
- 输入 `tma_ab2b_w4b_lite_d2k2n512.input.bin` 32768 B，sha256
  `ed13298534e49ca7734f94bb4524255bf89ac5a9f4cebc79cdd3e341119fcb4f`。
- Oracle 用精确 Fraction + `rn_f32` 逐 lane 计算，输出
  `tma_ab2b_w4b_lite_d2k2n512.expected.bin` 4096 B，sha256
  `a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba`。
  H1 行 0 前 8 lanes：`[3.358025074, 1.449074149, 3.598746777, 5.270102501, 5.813172340,
  5.587492943, 6.950618267, -4.950618267]`；行 1 前 8 lanes：`[3.716049671, 2.046296358,
  5.259839058, 23.690265656, 27.527679443, 24.769794464, 10.617284775, -8.617284775]`。
- 18 个偏离假设的 (行0,行1) 预测对两两不同，且与 H1 不同（`check_probe_w4b_predictions()==[]`）；
  观测到任一假设对即精确判别该机制；`c_off0/c_off2` 为行级观测（其中一行全 0）。

## 5. 判别与失败处置（表见 `meta.json` `result_matrix`）

| 观测 | 分类 | 处置 |
|------|------|------|
| `out[0:4096]` 与 H1 逐字节相同 | `h1_exact` | H1 确认（dispatch=2/K=2 偏移与两步舍入成立） |
| 与某假设对逐字节相同 | `hyp_<name>` | 记录该机制；FROZEN，不重试，离线扩探 |
| 仅一行匹配 H1 | `row_mismatch` | FROZEN；离线定位 block1 行偏移 |
| NaN/inf | `garbage_or_nan` | FROZEN；非法读/行生产者错误 |
| 输出短/缺失行 | `short_output`/`missing_row` | FROZEN |
| 超时/rc≠0/挂起 | `oob_hang` | 立即停止；FROZEN；不重试 |
| 行全 +0.0 | `zero_row` | FROZEN（C 偏移或操作数为 0） |

## 6. Guard / Runner（新合同与 fail-closed）

- Guard（`tools/xmnpu_guard.py` 最小 hunk）：新计划合同 `tma_probe_ab2b_w4b_lite_f32_plan`，
  独立 marker `P2-AB2b-W4bLite`，8 个不可豁免码 `PLAN_AB2B_W4B_{SHA,ELF_SHA,ARGS,TMA,U32,BUFFER,LAUNCH,LAYOUT}`；
  strict PASS `errors=0 waived=12`，`--no-waiver` 必须 `FAIL errors=12`。旧 W2/W3/W4a 合同与 SHA 未改。
- Runner `tools/xmnpu_p2_tma_probe_w4b_lite_run.py`（参考 W4a）：`.devlock` 锁内先校验远端
  `xmnpu_kgraph_run` SHA256（pin `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`，179896 B；
  缺失/不符 fail-closed，不记录后继续）；`timeout 30`；attempts=1；无重试/无变体切换；FROZEN；
  boot_id pin `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；health before/after + transition；
  `mkdir`（非 `-p`，冲突不 rm）；仅清理本轮时间戳目录；证据目录
  `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w4b_lite_<ts>/`（result.json、out.bin、runner.txt、
  guard_summary.txt、health_*.json、sha256sums.txt、run 脚本；失败写 FROZEN.json）。
- `--dry-run` 只做主机 preflight 并打印计划，不调用 adb/su、不写证据；`--run` 必须同时
  `--confirm-window`；多模式拒绝。

## 7. 主机测试证据（2026-12-29，全部离线）

- `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4b_lite.py --check` → `OK` + `GUARD: PASS`（strict
  `errors=0 waived=12`；`--no-waiver` `errors=12 FAIL`）。
- `tools/test_xmnpu_p2_tma_probe_w4b_lite.py` → **39 tests OK**：常量/几何、哨兵 pin、18 假设唯一性、
  plan 结构、新 ELF 非复用、合同唯一、模板校验、8 个 guard 负例码、ELF SHA 绑定、旧合同未动、
  emit 确定性/篡改、guard strict/no-waiver、runner pins/`--check`/篡改/无 confirm/多模式/`--dry-run` 零设备、
  时间戳、25 类输出分类、compare 全尺寸、成功证据与清理、SHA 不符/缺失/NaN/假设命中/超时/短输出/mkdir 冲突/
  证据目录已存在/health 前后失败/boot_id 不符/transition 异常/lock 91/92/cd 93。
- `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4b_lite_run.py --check` → `PRECHECK: PASS`；
  `--dry-run`（无设备）输出完整 pins/命令/脚本。
- 未运行：任何 adb/su/设备命令；未 push。

## 8. 单窗命令（待 lead 批准；本轮不执行）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ds_ab2b_w4b_lite"
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4b_lite.py --check
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4b_lite_run.py --dry-run
# 仅在 lead 明确批准后（单窗口、一次）：
tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4b_lite_run.py --run --confirm-window
```

前置：设备健康（adb/su id/boot_id=pin），无其他设备任务；持 `.devlock`；只允许本次单窗。
异常即停（FROZEN）；不得重试、不得切变体。

## 9. 风险与未决

- **OOB/挂起**：H1 下 B 最大行 2<8，几何在 tensor 内；但 `B box rows=2` 与 `dispatch=2`、`K=2` 组合为
  首次真机验证，仍可能触发未定义行为；故单窗 + timeout 30 + fail-closed。若 `oob_hang`：停，离线复盘。
- **未解字段**：未改 `f00/f10` 未解码位、C box、A/C 窗口；B 窗口/box 为已复核安全值（B8/W4a 同族）。
- **合同义务**：新 ELF 的 12 个 waived 策略项（2× d4c/06 + 10× d60）是已知模式；`--no-waiver` 负例证明
  waiver 未扩大/隐藏新检查；若 guard 检查数变化，waived 计数需同步并重新 emit/pin。
- **行 2..7 未定义**：仅比较 `out[0:4096]`；完整 C 缓冲长度 16384 作为输出路径校验。
- **未决**：若观测命中某假设，需按 `result_matrix` 设计下一探针（不在本轮）；W4b-lite 结果是否足以关闭
  P0-D 取决于 lead 对 H1 判据的验收。
