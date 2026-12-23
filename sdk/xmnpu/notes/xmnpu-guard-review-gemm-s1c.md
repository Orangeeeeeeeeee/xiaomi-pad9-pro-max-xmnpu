# xmnpu guard 独立审查：P-G1-S1c 三路最小对照（a/b/c）

- 审查者：kc-guard3（独立离线审查；未改 `tools/xmnpu_guard.py`，未登记，未触设备，未 commit）
- 日期：2026-12-23
- 审查对象：`artifacts/xmnpu/p2gemm_static/s1c/{a,b,c}/`（ELF + plan + input + expected + meta + SHA256SUMS）
- 背景：S1b 单窗真机 FAIL（`notes/xmnpu-p2-gemm-static.md` §14.1，guard §9.51 冻结）；S1c 用三路最小对照隔离“3 参数/u64 布局”“word8 count read”“S1b 数据体”三个因子。
- 结论：**三路均无 blocking 离线问题，建议全部登记为 device NOT RUN；窗口按 a→b→c 逐路单次执行。c 的 `a00 T=4/5` 语义与 rows1..7 未定义属于 device-only risk，不阻断离线审查，但阻断/限定真机窗口。**

## 0. 结论摘要

| 变体 | 隔离因子 | 离线结论 | guard strict（未登记） | 建议 |
|---|---|---|---|---|
| a | 3 参数 / `u64:1@slot4` / plan 计数绑定 | 可登记；ELF 144 词与 static8 逐词相同，仅 kernel/module 名、`k_arg`、plan 参数变化 | ELF/plan errors=18（policy-only） | 登记 ELF+plan，device NOT RUN；窗口第 1 |
| b | word8 `d44`→`d02/13` count read | 可登记；仅 word8 变化，无回边/循环/`d02/13 0xC004` | ELF/plan errors=18（policy-only） | 登记 ELF+plan，device NOT RUN；窗口第 2 |
| c | S1b 20 词数据体放入 stock 骨架 | 可登记；无回边/循环/`d4c/02`；仅比较 row0，rows1..7 未定义 | ELF/plan errors=12（policy-only） | 登记 ELF+plan，device NOT RUN；窗口第 3（风险最高） |

- 三路均无 hard error；未登记 strict 的 finding 全部是既有 policy 类：`ISA_CTRL_UNVERIFIED`（`d4c/06`×2）+ `ISA_SYNC_UNVERIFIED`（`d60` 未验证变体；a/b×16、c×10）。
- 三路均无 `d4c/02`、`d54/02`、`d02/13 0xC004`、`d02/06`、`d00/06`、`d4c/0d`、`d4c/0f`；`d44` 只有前向 early-exit 分支，无回边/无界循环。
- 建议登记对象：a/b/c 三个 ELF SHA 加入 `REVIEWED_P1_ELF_SHA256`，三个 plan SHA 加入 `BASELINE_PLAN_SHA256`；不加入 `DEVICE_FAILED_*`；loop8/S1b 条目不变。无需新增 waiver 机制，现有 policy-only waiver 已覆盖。
- 需 lead/作者修正的文档/元数据项（不影响已审 SHA）：lead 消息中“a/b 用 4 u32 args”“c row0 y=B*(x+1)”与产物不符（a 为 3 参数 `u64:1`；c 为 `row0*row1`，row0 常量 -1.5）；notes §14.4 的 sync 形态描述不完整；a/b meta 的 `semantics` 文案 `602/01 ADD` 与实际 word37 `602/33` 不一致（描述性字段，不影响 expected）。

## 1. 重算 SHA 表（独立 `sha256sum`）

所有 `SHA256SUMS` 5 项均 `OK`；每目录 6 个文件（5 个产物 + `SHA256SUMS`）。

| 变体 | 文件 | 字节 | SHA-256 |
|---|---|---|---|
| a | `probe_ProbeGemmStaticS1cAArgsU64F32_bd45184a87.elf` | 2712 | `bd45184a87ca7bec66501e337d0cd9444342bbc2894e5ac32bb5737adffd0d9a` |
| a | `gemm_static_s1c_a.xkg` | 471 | `64455650786f2ef19c072f68962bfdfd12b2d2b3a83fbbe9b23830c5951db651` |
| a | `gemm_static_s1c_a.input.bin` | 16384 | `927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c` |
| a | `gemm_static_s1c_a.expected.bin` | 16384 | `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f` |
| a | `meta.json` | 9018 | `ea4736182f455cc007a27fe8792e6dc6b54987ce804ecc7e16ef464fb3704c41` |
| a | `SHA256SUMS` | — | `1b84474987ad1108c3983691bc2e6151fce24bd659d20910aed16f8f2fab345d` |
| b | `probe_ProbeGemmStaticS1cBCountReadF32_9991c0f115.elf` | 2720 | `9991c0f115af268633e47fa2fc22282c0a539fcbe90bf10d68cd1609a31a97e4` |
| b | `gemm_static_s1c_b.xkg` | 482 | `ec5fbf76642f57546057dd32f34dd5c2697070af9c2108c97a96095dc6d86c1c` |
| b | `gemm_static_s1c_b.input.bin` | 16384 | `927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c` |
| b | `gemm_static_s1c_b.expected.bin` | 16384 | `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f` |
| b | `meta.json` | 8549 | `05a4695338f06f368d2b44b6f897417cdeb5ebc38ee982870a6db77c4d045844` |
| b | `SHA256SUMS` | — | `6e4818cb279ae5706959b65990ac3869a5026e7b5381b922eda26d1b76226ca2` |
| c | `probe_ProbeGemmStaticS1cCBodyOnlyF32_9a471c35e9.elf` | 2712 | `9a471c35e9b46dec3a2b4f69270741c5c016185806f2edd65aee053c1e8723c8` |
| c | `gemm_static_s1c_c.xkg` | 485 | `be9fe55940517af659cc00bc760a95ea169e5d5233f4d2adf119078b8520e6fd` |
| c | `gemm_static_s1c_c.input.bin` | 16384 | `a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130` |
| c | `gemm_static_s1c_c.expected.bin` | 2048 | `6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181` |
| c | `meta.json` | 9562 | `30cd2995f8f2047817fb73248f7cf5c1c08b55967fdfd66285e1776796cb6c40` |
| c | `SHA256SUMS` | — | `ab5d57422d80b8de44d06769c24866de3688b2c21a7920ac76ed8b84a5f9d49e` |

- 与 `notes/xmnpu-p2-gemm-static.md` §14.3 及 lead 消息逐项一致；c 的 meta 为修正后的 `30cd2995…`（9562 B），a/b 未变。
- 复现：`cd artifacts/xmnpu/p2gemm_static/s1c/<v> && sha256sum -c SHA256SUMS`。

## 2. ELF 逐词/结构复核

### 2.1 与 static8 / stock / S1b 的差异

| 变体 | 词数 | 逐词关系 | 结论 |
|---|---|---|---|
| a | 144 | 与 static8 144 词完全相同；仅 kernel/module 名、`k_arg`、plan 参数不同 | 声明一致 |
| b | 144 | 与 static8 仅 word8 不同：`d44f7f0200000017`→`d02faf1300006004` | 声明一致 |
| c | 144 | `stock[0:35] + S1b[35:55] + stock[102:106] + stock[106:130] + [stock[130]] + NOP×60` | 声明一致；独立重组逐词相等 |

- 三路 ELF 均为 ELF64 LE、`.k_text` 144 词（1152 B）、`.bss=0x20000`、`.dsmem` 符号存在（`llvm.xmnpu.kernel.<kernel>.dsmem`，size 0x20000）。
- ABI 均为 `1c0b00012026000018000000`（sreg=28、vreg=11、dsmem=128、control=0x2620、mode=0x18）；`info` 均为 `000000000000000007000000`（word2=7）。
- `k_arg`：a=`000302030403`（A@0、C@2、u64@4）；b/c=`0003020304020502`（A@0、C@2、u32@4、u32@5）。与 plan 参数数一致：a 3 个、b/c 4 个。
- 无新增危险 opcode：三路均无 `d4c/02`、`d54/02`、`d02/13 0xC004`、`d02/06`、`d00/06`、`d4c/0d`、`d4c/0f`。`d00` 家族（`d00/20`×4、`d00/21`×4、`d00/23`×4）与 stock/static8 相同，未新增变体。
- 控制流：`d44/02` 仅前向 early-exit；a/b 为 word8→32、word106→131，c 为 word8→32、word58→83；`s247` 在 word7 置 6、在 word105（a/b）/word57（c）置 1，正常路径不跳转；无回边、无循环、无 `d4c/02`。
- `d4c/06` marker：a/b 在 word34、102；c 在 word34、54。`d60` 分布：a/b 共 16 词（`d60/00`×2、`d60/01`×10、`d60/02`×4）；c 共 10 词（`d60/00`×2、`d60/01`×4、`d60/02`×4）。guard 的 `d60/02 b4=0x2 b5l=0x1` 是未验证变体的代表字段，计数 16/10 为全部未验证 `d60` 词。
- b 的 word8 `d02/13` 读取 `0x6004`（u64 count 到 s250）；无 `d02/13 0xC004` 更新、无回边，因此不构成循环。a/c 无 `d02/13`。
- TMA 几何：a/b 为 static8 的 8×`a00`（T=0,2,3,4,5,6,7,8）+8×`a20`；c 为 S1b 的 2×`a00`（T=4,5）+1×`a20`（T=8）。A/C box 均为 512×8 f32，buffer 16384 B，无负 offset/超大 box/越界写。
- c 只有 1 个 `a20` store（word50），C 窗口 rows1..7 未计算/未写；meta 已声明 `undefined_output_rows=[1..7]`、`computed_output_rows=[0]`、`kernel_a_rows_used=[0,1]`、`kernel_a_rows_loaded_unused=[2..7]`。输出 buffer 仍为 16384 B，TMA store 8 行，无越界；rows1..7 为未定义数据，不比较。
- a/b 的 8 个 `a20` 覆盖 8 行；c 的 1 个 `a20` 只覆盖 1 行。三路均无未初始化读：A 窗口由 TMA 加载；c 的 C rows1..7 是未写而非读未初始化；a/b 全 8 行计算并写回。

### 2.2 参数/ABI 语义

- a 的 3 参数布局：`k_arg` 3 项、plan `arg=u64:1`；u64 占 slot4/5，kernel 核体与 static8 相同且不读 count，因此该参数在核内是惰性的（用于隔离参数布局/ABI，不构成循环）。guard ABI 检查通过。
- b/c 的 4 参数布局：`k_arg` 4 项、plan 两个 `arg=u32:0`；b 的 word8 count read 读取 slot4/5 组成的 u64（两 u32 均为 0），无循环使用；c 不读 count。
- 三路 `arg` 顺序均为 A TMA、C TMA、count 参数；与 `k_arg` 槽位一致。无 `arg=u64:1` 与 `u32:0` 混用错误。
- 与 lead 消息的差异：lead 称“a/b 用 4 u32 args”，实际 a 为 3 参数 `u64:1`，b/c 为 4 参数；lead 称“c row0 y=B*(x+1)”，实际 c 为 `row0*row1`（row0 常量 -1.5）。以产物/notes §14.2 为准。

## 3. Plan 解析

三路 plan 均为 3 行非注释（2 个 buffer + 1 个 node）+ 3 行注释；无 deps、无 subbuf、无 in-place、无额外 buffer。

| 变体 | buffers | node args | launch |
|---|---|---|---|
| a | `buf a 16384 zero`、`buf c 16384 zero` | `arg=tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1`、`arg=tma:c:3:1:512,8,1:512,8,1,1:512,8,1,1`、`arg=u64:1` | `block=512 dispatch=1 traversal=0 shared=0x20000` |
| b | 同上 | 两个 TMA 同上 + `arg=u32:0`、`arg=u32:0` | 同上 |
| c | 同上 | 两个 TMA 同上 + `arg=u32:0`、`arg=u32:0` | 同上 |

- 独立解析确认：buffer 名/大小/zero 标志、node 数=1、ELF/kernel 名、TMA 描述符 `fmt=3`（f32）、gid 0/1、box 512×8×1、3 个几何段均为 512×8×1、参数顺序与数量、launch 字段全部与 meta/生成器一致。
- 无 `deps`/`subbuf`/in-place；无负数/零/非整数/N>8 的 plan 字段；a 的 `u64:1` 与 b/c 的两个 `u32:0` 均与 `k_arg` 一致。
- guard 的 plan 校验不校验 plan SHA/几何/参数语义（只做通用结构/ELF 绑定/策略 finding）；设备脚本另行 pin plan SHA、生成器逐字节相等、meta/plan 检查。因此“guard PASS”不等于 plan 几何已审，窗口必须以设备脚本的 pin 为准。

## 4. Expected 独立复核

- a/b：input = static8 input `927d0b92…`（16384 B，8×512 f32）；expected = static8 expected `06d97fbc…`（16384 B）。独立 numpy：`y = rn(x + 1.0f)` 对 8 行全量计算，逐字节相等；全部有限。
- c：input = S1b input `a25dab54…`（16384 B，8×512 f32；row0 全常量 -1.5，row1 为边界值）；expected = S1b expected `6d7cef74…`（2048 B，仅 row0）。独立 numpy：`acc=+0.0f; prod=rn(x[0,i]*x[1,i]); out[0,i]=rn(acc+prod)`，逐字节相等；全部有限；rows1..7 不参与比较。
- 三路 expected 均为固定种子生成（static8 seed 20261223；S1b seed 20261225），无随机/运行时生成；输入/expected 已持久化。
- 语义歧义：c 的 `a00 T=4/5` 是否对应输入 rows0/1 未独立证明（notes §12.5 已列歧义；S1b 真机 FAIL）。离线只能确认“按作者声明的 row0/row1 语义，expected 与输入逐字节自洽”；若 T=4/5 实际映射 rows4/5，c 的 expected 不成立。这是 c 的主要 device-only risk。
- 与 lead 消息的差异：c 不是 `y=B*(x+1)`，而是 row0*row1（row0=-1.5）；a/b 是 8 行 `x+1`。

## 5. Guard 结果与登记建议

### 5.1 当前未登记 strict/no-waiver

| 对象 | strict/no-waiver 结果 | findings |
|---|---|---|
| a ELF | FAIL errors=18 warnings=0 infos=1 waived=0 | `ISA_CTRL_UNVERIFIED`×2（`d4c/06` @0x110）+ `ISA_SYNC_UNVERIFIED`×16（`d60` 未验证变体 @0x70） |
| a plan | FAIL errors=18 warnings=0 infos=0 waived=0 | 同上（来自内嵌 ELF） |
| b ELF | FAIL errors=18 warnings=0 infos=1 waived=0 | 同 a |
| b plan | FAIL errors=18 warnings=0 infos=0 waived=0 | 同 a |
| c ELF | FAIL errors=12 warnings=0 infos=1 waived=0 | `ISA_CTRL_UNVERIFIED`×2 + `ISA_SYNC_UNVERIFIED`×10 |
| c plan | FAIL errors=12 warnings=0 infos=0 waived=0 | 同 c ELF |

- 全部为 policy-only；无 hard error。`--lax` 可通过（仅 warnings）。
- 当前 `tools/xmnpu_p2_gemm_static_device.py --check --variant s1c_a|b|c` 均 rc=1，原因仅为 `guard strict not PASS`（errors=18/18/12）；`--check` 无 adb 调用。S1b `--check` 仍因 §9.51 frozen rc=1。

### 5.2 登记建议

- **建议三路全部登记为 device NOT RUN**（离线候选；guard strict 是设备脚本 `--run` 的前置条件）。若 lead 要按风险分级，可先登记 a/b，c 待 a/b PASS 后再登记；但三路均为 policy-only，且 c 的 device-only risk 由窗口顺序控制，不构成离线登记障碍。
- ELF SHA 加入 `REVIEWED_P1_ELF_SHA256`（`tools/xmnpu_guard.py:694` 起；建议插在 v5safe 条目之后，约 line 721）：
  - `bd45184a87ca7bec66501e337d0cd9444342bbc2894e5ac32bb5737adffd0d9a`（s1c_a）
  - `9991c0f115af268633e47fa2fc22282c0a539fcbe90bf10d68cd1609a31a97e4`（s1c_b）
  - `9a471c35e9b46dec3a2b4f69270741c5c016185806f2edd65aee053c1e8723c8`（s1c_c）
- plan SHA 加入 `BASELINE_PLAN_SHA256`（`tools/xmnpu_guard.py:1289` 起；建议插在 v5safe chain8 之后，约 line 1312）：
  - `64455650786f2ef19c072f68962bfdfd12b2d2b3a83fbbe9b23830c5951db651`（s1c_a）
  - `ec5fbf76642f57546057dd32f34dd5c2697070af9c2108c97a96095dc6d86c1c`（s1c_b）
  - `be9fe55940517af659cc00bc760a95ea169e5d5233f4d2adf119078b8520e6fd`（s1c_c）
- 注释建议：`# 2026-12-23 (kc-guard3 review notes/xmnpu-guard-review-gemm-s1c.md; guard §9.53): P-G1-S1c a/b/c; device NOT RUN; ...`。无需新增 waiver 机制；现有 policy-only waiver 覆盖 `d60`/`d4c/06`。
- **不要**加入 `DEVICE_FAILED_*`；loop8 `940297cf…`/`ce79ab0e…` 与 S1b `b9c8850e…`/`1d0d0f7d…` 保持原状（S1b 仍冻结，loop8 仍拒绝/offline-only）。
- 登记后预期：ELF/plan strict PASS，waived=18/18/12；`--no-waiver` 仍 FAIL（errors=2，计数 16+2 / 16+2 / 10+2）。`--check` 预期 rc=0。
- guard 已知缺口（本审查再次确认）：plan SHA 登记会把内嵌未登记 ELF 的 policy findings 一并降级；plan 几何/buffer 大小不在 guard 校验范围；policy-clean 变异可绕过 guard。设备脚本必须独立 pin ELF/plan/input/expected/meta 完整 SHA 与生成器逐字节相等，不能仅凭 guard PASS 派发。
- 测试建议：新增/扩展 registry 测试（如 `tools/test_xmnpu_guard_gemm_s1c_registry.py` 或扩展现有 `test_xmnpu_guard_gemm_v5_registry.py`），断言三路 ELF/plan strict PASS（waived=18/18/12）、`--no-waiver` FAIL、S1b/loop8 仍拒绝、旧 SHA 不被覆盖；未发现 `test_xmnpu_guard.py` 对 `REVIEWED`/`BASELINE` 集合长度的断言，现有 184 项回归通过。当前本地测试：gemm 728/728、device 57/57、guard 184/184、preflight 65/65。

## 6. Device 脚本与窗口建议

### 6.1 脚本行为核查

- `tools/xmnpu_p2_gemm_static_device.py --check --variant s1c_a|s1c_b|s1c_c`：host-only，不调用 adb；pin ELF/plan/input/expected/meta SHA；检查 frozen 表、生成器逐字节相等、meta/plan 合同、guard strict。当前 rc=1 仅因未登记 guard strict（预期）。
- `--run`：必须 `--confirm-window` 且只允许一个 variant；先 `local_preflight(require_guard_strict=True)`，任一问题即拒绝；再检查设备健康（boot_id、uptime、uid=0），push，持锁运行 runner，`timeout 30`，单次、无重试、无 variant switch；比较输出后清理 remote 目录。a/b 比较 16384 B 全量；c 比较 `out[0:2048]`，但要求全输出 16384 B。
- 设备测试 57/57（mock adb）覆盖 pin/meta/plan/contract、未登记拒绝、c row0 比较、S1b/S1/K2/K4 frozen 拒绝；无真实设备调用。
- 未登记前禁止 `--run`；`--check` 当前失败是预期，不是产物错误。

### 6.2 窗口顺序

**建议 a→b→c（安全优先）**，与 notes §14.4 一致；lead 消息建议的 c→a→b 是信息量优先的备选，但 c 的 device-only risk 最高（`a00 T=4/5` 语义、rows1..7 未定义），建议放在 a/b 之后。若 lead 坚持 c 先，需明确接受 c 的 T 语义风险并在失败时立即冻结。

| 顺序 | 变体 | 成功判读 | 失败判读/动作 |
|---|---|---|---|
| 1 | a | 全 16384 B == expected `06d97fbc…`；guard strict PASS waived=18；health 前后 boot_id 不变、uptime 单调、uid=0；attempts=1、retry=false；cleanup 成功 | 归档证据；a ELF/plan 移入 `DEVICE_FAILED_*`；停止，不跑 b/c；3 参数/u64 布局因子 implicated |
| 2 | b | 全 16384 B == expected `06d97fbc…`；guard strict PASS waived=18；健康/清理同 a | 归档并冻结 b；停止；word8 count read 因子 implicated |
| 3 | c | `out[0:2048]` == expected `6d7cef74…`；全输出 16384 B；guard strict PASS waived=12；rows1..7 不比较；健康/清理同 a | 归档并冻结 c；停止；S1b 数据体/`a00 T=4/5` 语义 implicated |

- 每路只作一次单窗口；任何异常/失败立即归档、冻结、通知 lead，不重试、不切换 variant。
- 窗口命令（待登记 + lead 批准后）：
  ```bash
  tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1c_a
  tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --run --confirm-window --variant s1c_a
  # 之后按批准顺序替换为 s1c_b / s1c_c
  ```
- 失败冻结流程：保留 evidence 目录；将失败 ELF/plan SHA 加入 `DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256`；在 `notes/xmnpu-guard.md` 新节记录窗口时间、输出 SHA、健康/清理、根因假设；通知 lead；不重试。

### 6.3 Device-only risk 清单（不阻断离线审查，阻断/限定真机窗口）

1. **c 的 `a00 T=4/5` 语义**：T 是否对应输入 rows0/1 未独立证明；S1b 真机 FAIL；若实际映射 rows4/5，c 的 expected 不成立。c 窗口前应明确接受该风险，失败即冻结。
2. **b 的 word8 `d02/13` count read**：在 TMA setup 前读 u64 count 到 s250；无循环/回边，但该指令语义未真机验证；guard 仅 policy-only。
3. **`d60` 未验证变体**：a/b 16 词、c 10 词（`d60/00`、`d60/01`、`d60/02` 多种 b5l/low）；guard policy-only；static8 真机 PASS 使用同类形态，但 S1c 新组合未验证。
4. **`d4c/06` marker**：a/b/c 各 2 个；guard policy-only；static8 真机 PASS 使用同类形态。
5. **`d00` 家族**：`d00/20`、`d00/21`、`d00/23` 各 4 个；与 stock/static8 相同，未新增变体；guard 未报 hard。
6. **c rows1..7 未定义**：只有 1 个 `a20` store；输出 buffer 16384 B，TMA store 8 行；rows1..7 不比较。无越界/未初始化读，但输出非全定义。
7. **a 的 u64 参数惰性**：核体与 static8 相同，不读 count；该窗口只验证参数布局/ABI，不验证 count 语义。
8. **plan-SHA waiver 缺口**：guard 的 plan 登记可掩盖未登记 ELF 的 policy findings；设备脚本的完整 SHA pin 是必要补偿。

## 7. 文档/元数据不一致（需 lead/作者修正，不改变已审 SHA）

- lead 消息：a/b 的 plan 参数描述为“4 u32 args”不准确；a 为 3 参数（`arg=u64:1`），b/c 为 4 参数（两个 `arg=u32:0`）。c 的语义描述“row0 y=B*(x+1)”不准确；实际为 `row0*row1`（row0 常量 -1.5）。
- `notes/xmnpu-p2-gemm-static.md` §14.4 的 sync 描述只列了 `d60/01 b5l=4 low=0x7000` 等部分形态；实际 a/b 有 16 个未验证 `d60` 词（`d60/00`×2、`d60/01`×10、`d60/02`×4），c 有 10 个（`d60/00`×2、`d60/01`×4、`d60/02`×4）。guard 输出中的 `d60/02 b4=0x2 b5l=0x1` 是代表字段，不是全部变体。
- a/b `meta.json` 的 `semantics` 文案写 `602/01 ADD mode=1 srcB=v10`，实际 word37 为 `602/33`；该字段为描述性，不影响 expected/输入/输出 SHA。若修正 meta 会改变 meta SHA 与 device 脚本 pin，需重新发射并复审；不建议在窗口前改动。
- 每目录实际 6 个文件（5 个产物 + `SHA256SUMS`）；lead 消息“5+2 文件”计数不准确（不影响审查）。
- 以上均非 blocking；建议在 lead 汇总/notes 中修正文字，保持已审 ELF/plan/input/expected/meta SHA 不变。

## 8. 复现命令与证据

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"

# SHA 重算
for v in a b c; do (cd artifacts/xmnpu/p2gemm_static/s1c/$v && sha256sum -c SHA256SUMS); done

# guard 未登记 strict/no-waiver（当前预期 FAIL policy-only）
for v in a b c; do
  tools/mlvenv/bin/python tools/xmnpu_guard.py elf artifacts/xmnpu/p2gemm_static/s1c/$v/*.elf --no-waiver
  tools/mlvenv/bin/python tools/xmnpu_guard.py plan artifacts/xmnpu/p2gemm_static/s1c/$v/*.xkg --no-waiver
done

# 独立 ELF/plan/expected 复核（一次性脚本，未入库）
tools/mlvenv/bin/python /tmp/kcrev_s1c/verify.py

# 本地测试
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static_device.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py

# host-only 设备脚本检查（当前未登记预期 rc=1）
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1c_a
```

- 证据：`/tmp/kcrev_s1c/verify_final.out`（独立复核输出）、`/tmp/kcrev_s1c/guard_reg2.out`（guard 登记/负例模拟）、`/tmp/kcrev_s1c/check_s1c_*.out`（host-only `--check`）。
- 本审查未执行任何 adb/设备命令；未修改 `tools/xmnpu_guard.py`；未登记；未 commit。

## 9. 最终建议

1. **可登记**：a/b/c 三个 ELF + 三个 plan 全部登记为 device NOT RUN；按 §5.2 的 SHA 与插入位置；不加入 `DEVICE_FAILED_*`；loop8/S1b 不变。
2. **窗口顺序**：a→b→c（安全优先）；每路单次、持锁、timeout 30、健康/清理、无重试；失败即冻结。
3. **c 的限定**：c 的 `a00 T=4/5` 语义与 rows1..7 未定义是 device-only risk；建议在 a/b PASS 后再跑 c，并在窗口记录中明确该风险。
4. **文档修正**：lead 汇总与 notes §14.4 的上述文字不一致项由 lead/作者修正；不要改动已审 SHA。
5. **测试补充**：登记后新增/扩展 registry 测试，断言三路 strict PASS/waived 计数、`--no-waiver` FAIL、S1b/loop8 仍拒绝；现有 184 guard 测试无集合长度断言。
