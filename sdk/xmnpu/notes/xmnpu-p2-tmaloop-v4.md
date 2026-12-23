# xmnpu P-L2a v4 探针与 dsmem/.bss 根因

日期：2026-12-23（task-102，离线阶段；**未触设备**）
状态：本地 169/169 PASS；4 个 v4 ELF/plan 等 kc-guard2 task-115 登记、lead 真机窗口；
**禁止在登记+窗口批准前运行 v4**。v1/v2/v2a/v3a 全部冻结，不再使用。

相关文件（均为新文件，未改既有冻结工具）：
- `tools/xmnpu_p2_tmaloop_v4.py`（生成器/结构检查/仿真/plan）
- `tools/test_xmnpu_p2_tmaloop_v4.py`（本地测试，169 passed）
- `tools/xmnpu_p2_tmaloop_v4_device.py`（单次窗口脚本；默认 `--check` 不触 adb）
- `artifacts/xmnpu/p2tmaloop_v4/`（4 变体 ELF/plan/input/expected/meta/index）
- 历史探针：`notes/xmnpu-p2-tmaloop-v2.md`、`notes/xmnpu-p2-tmaloop-v3.md`、`notes/xmnpu-p2-loop-semantics.md`

## 1. 根因发现：`.k_abi` dsmem 单位与 ELF `.bss` 尺寸不一致

`tools/xmnpu_asm.py` 的两个 API 对 dsmem 的单位不同：
- `A.make_abi(..., dsmem=N)`：`N` 是 **1 KiB 单位**，编码进 `.k_abi` resource 字段 bits[27:17]。
  stock DemoAdd `.k_abi` resource = `0x01000320` → `(>>17)&0x7ff == 128`（=128 KiB）；
  stock unaryABSFloat resource = `0x01000a1c` → 128；`sreg/vreg` 分别为 32/3 与 28/10。
- `A.kernel_def(..., dsmem=B)`：`B` 直接作为 `.bss` 字节数（`xmnpu_elf` 内部 align 512），
  即它决定 ELF PT_LOAD RW 的 `p_memsz` / `.bss`。

证据（`readelf -lW` 看 PT_LOAD RW 的 memsz；`readelf -A`/解析 `.k_abi` 看 resource）：

| ELF | `.k_abi` dsmem units | 期望/实际 `.bss` | 结论 |
|---|---:|---:|---|
| stock `elf22_DemoAddKernel.elf` | 128 (`0x01000320`) | `0x020000` | 正常（单 kernel 128 KiB） |
| stock `control_unaryABSFloat.elf`（57 kernel 原样 ELF） | 128 each（resource `0x01000a1c`） | `0x720000`（57×0x20000） | 正常 |
| **v1/v2/v2a/v3a 探针**（`9f5e68ad`、`3bc935fe`、`3c46ba06`、`7d922e37`） | 128 | **`0x000080`** | **少分配 1024×** |
| **guard2 gemm 探针**（`probe_ProbeGemmOuterF32_9b1b771b76.elf` 等） | 128 | **`0x000080`** | **同 bug；StreamSync=10/14 很可能同因** |
| v4 四变体（本次修复） | 128 | **`0x020000`** | 与 stock DemoAdd 单 kernel 一致 |

v1/v2a 真机返回 rc=0 但输出全零（未报 StreamSync），v3a 真机 StreamSync=14/DeviceSync=14（12.070 ms），
很可能都是：stock A/C setup 绑定 dsmem 窗口 `0x800`/`0x20000`，但在 128 B 的 BSS 上越界/非法。
v3a 同时缺少 C cleanup 前缀（见 §2），因此 **不能**把 v3a 失败只归因于 BSS；v4 一次修复两项。
修复方法（v4）：`DSMEM_UNITS=128`、`DSMEM_BYTES=131072`；`V4_ABI=A.make_abi(28,10,DSMEM_UNITS,...)`；
`A.kernel_def(..., dsmem=DSMEM_BYTES, abi=V4_ABI, ...)`。meta 写 `abi_dsmem_units=128`、
`dsmem_bss_bytes=131072`；测试新增 `readelf -lW` 断言 `.bss memsz == 0x020000` 与 `.k_abi` dsmem=128。
建议后续（冻结解除后）：在 `xmnpu_asm.kernel_def/make_abi` 文档与校验中明确单位（避免再次混用）。

## 2. v4 四变体设计

所有变体均：96 words / 768 B text；ELF text `.bss=0x020000`、TEXT 128B 对齐；ABI 与 stock unary 相同：
`sreg=28, vreg=10, control_raw=0x2620, mode_raw=0x18, info word2=7`；`.k_arg = [0x0300, 0x0302, 0x0304]`
（TMA A@slot0、TMA C@slot2、u64 count@slot4）；plan 用 `arg=tma:a/c:3:fmt:...:512,count,1...` + `arg=u64:count`，
`block=512 dispatch=1`。

指令布局（以 `cleanup2` 为例；`static2` 仅 body 不同，见下表）：
- `0..7`：stock unary 前缀（逐字）。
- `8`：`d02/13 s250 = [0x6004]`（count u64；`0xD02FAF1300006004`）。
- `9..33`：stock unary A setup 25 字（逐字；含 `c00/50 low=0x800` + `c00/20 low=0x20800`、`f00`@29 `0x0F0000000001700C`）。
- `34`：第一枚固定 stock `d4c/06` marker（`0xD4C00F0600000000`）。
- `35..42`：循环不变量 setup：`movi_v v1=2`、`602/33` ramp v0=4i、v4=0、v5=C 窗口基址（`WINDOW_C_BASE`）、v6=STRIDE（`0x800`）、v7=`0x3F800000`（f32 1.0）。
- `43..53`（loop 模式，count 次）：
  - 43 `a00 b5l=4 T=4`（A→SMEM tile 4；offset 由 v4 提供）
  - 44 `d60/01 b5l=4 low=0x7000`（load wait；sync0 变体为 low=0）
  - 45 `602/01 reg=1,src_a=1,src_b=7,mode=1`（f32 add：输出 lane = 输入 + 1.0f）
  - 46 `a20 b5l=4 T=5`（SMEM tile 5→C）
  - 47 `d60/01 b5l=4 low=0x7000`（store wait；sync0 为 low=0）
  - 48 `602/14 reg=4`（v4 += v6，A 偏移推进 0x800）；49 `602/14 reg=5`（v5 += v6，C 偏移推进 0x800）
  - 50/51 `movi_s 12/13=7`；52 `d02/13 s250=[0x6004]`（count s12/s13 更新）；53 `d4c/02` 回跳 43（PC 基址，不用 delay slot）
- `54..58`：`d60/01 b5l=7`、`d60/02 b5l=3`、第二枚 `d4c/06` marker、stock cleanup 前缀 3 字（`57..59`）、`d44/02`@60 → C cleanup。
- `61..84`：stock unary C setup 24 字（逐字；含 `c00/50 low=0x802`、`c00/20 low=0x20802`、`f10`@82 low=0x100c、sync@83、cleanup `d00/21 s247=0xf7`@84）。
- `85`：EXIT（`0xD400000100000000`）；`86..95`：NOP（`0xD400000000000000`）填充到 96 words。
- `static2`：prefix/A setup/setup 同 0..42；body 为 `emit_row()` 两次（每行 7 字：a00/sync/add/a20/sync/adv v4/adv v5，占 43..56），无 s12/s13、`d02/13`、`d4c`；suffix 从 57 开始（sync7/sync3/marker 57..59、cleanup 60..62、d44@63→87、C setup 64..87、EXIT@88、NOP 89..95）。

变体：
| 变体 | count | P3/box rows | input/expected bytes | 差异 | 预期判据 |
|---|---:|---:|---:|---|---|
| `cleanup2` | 2 | 2 | 2×512×4=4096 | v3a loop + cleanup 前缀；loop sync low=0x7000 | 若 BSS+cleanup 正确：`out = in + 1.0` 逐位一致 |
| `static2` | 2 | 2 | 4096 | 无 count 读/无 d02/13+d4c；静态展开两次，逐次 a00/ALU/a20 | 若循环+d02/13 有问题而静态路径可用：PASS；若仍 FAIL → setup/TMA/sync 本身问题 |
| `geom8` | 8 | 8 | 16384 | 与 cleanup2 同，但 count=8、P3 box rows=8（stock unary 几何） | 验证 box_rows>2 / 8 行几何可用（v3a 之前是 rows=2） |
| `sync0` | 2 | 2 | 4096 | 与 cleanup2 同，但两处 loop sync `low=0`（stock loop 常见形式） | 若 0x7000 wait 形式与 stock f00 配对不合法而 low=0 合法：PASS → 下一步收敛 sync 语义 |

注意：v4 的 `geom8` 用 `P3 rows=8`，与 `notes/xmnpu-multiblock.md` 中 DemoAdd 的 `P3[1]=1`
（dispatch=R 时每 block 1 行）并不矛盾地直接比较，而是待设备验证的独立变量；失败/成功都写入判据表。
除上述差异外，四个 ELF 的 prefix/setup/cleanup/ABI/k_arg 均逐字相同。

## 3. 本地验证与 SHA256（`.bss=0x020000`）

`tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v4.py` → **169 passed, 0 failed**：
结构、负例（额外 marker、f00/f10 破坏、偏移/sync/分支/count 篡改、删 EXIT 等）、ELF 解析、
`readelf .bss=0x020000`、k_abi dsmem=128、numpy 仿真 `out=in+1.0`、plan==generator、落盘一致、guard `--lax`。
`tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v4_device.py --check` → host-only
sha/structure/sim/plan PASS；`--all --check` 四个均 PASS；strict 目前：
cleanup2/geom8/sync0 12 errors，static2 14 errors（**等待 kc-guard2 task-115 登记**）。

| 变体 | ELF sha256 | plan sha256 |
|---|---|---|
| cleanup2 | `803393d35ed47bc13a19407ade21f16cba9b6c834a6fedb8c61510b7af41a690` | `4721dc01ff207d07d5cd23dc191a4cfe43edbf9cc886c44cc8ffa17b43475e02` |
| static2 | `9d6c2735c979c43077a1d4c67da744b5443178082ca058aaebadedd26436af98` | `cc44a9c6fba1e71b75c7cbc125d1c9e2a2b79a3942c9edfd86cdaa2bac5b7216` |
| geom8 | `ec965d819b8d1204d61938bc3b2fd7cec3d4b003ee40f754510a42697acfa4b0` | `9a3ed92fdd8e2795be54a49a30863e22ee33079f300ed2c4952a5021eeea98a6` |
| sync0 | `db8853fb1e71a9dc4d385450c82b6fb7f0c152992f990cc116f5bd6722bbf0b7` | `37e6b5c42e249b46c7e8ebf80b055f407b421a0e691f6b21dfdf62de73086897` |

input/expected：cleanup2/static2/sync0 用 `v4_*.input.bin` sha
`dc2a20e4de198bb5d95809747e271d2641d5fa52a2b453d729eb8516f1ddf730`，expected
`a4618f45b3d4bd93b2f5dd0fdcaccc017772251e720b40996b22544db9e8ab8d`；geom8 input
`927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c`，expected
`06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f`。
旧 v4 0x80 BSS ELF（`967aa1d462`/`44a16adbc8`/`fc91cdd57a`/`94c6e91b14`）已从 artifacts 删除，
从未发 guard2/lead，不得使用。此前 v1/v2a/v2/v3a/gemm 产物的 bug 见 §1，不在此重发。

## 4. 真机脚本与安全流程（`tools/xmnpu_p2_tmaloop_v4_device.py`）

- `--check`（默认）：不触 adb；校验 pinned SHA、ELF 结构、numpy 仿真、plan==generator、`.bss=0x020000`、
  guard strict 状态；本地通过返回 0，并打印 `GUARD STRICT ... FAIL/PENDING`（等待登记）。
- `--check --strict-check` / `--run --confirm-window`：要求所选变体（及可选 control）guard strict PASS；
  `--run` 还需 `--confirm-window`，双重门禁后才允许 adb。
- 变体选择：默认仅 `cleanup2`（单变体最小窗口）；`--variants cleanup2,static2,...` 指定顺序；
  `--all` 固定顺序 `cleanup2 → static2 → geom8 → sync0`。`--with-control` 可在前面加跑 stock
  unaryABSFloat（依赖 `artifacts/xmnpu/p2tmaloop_v3` 中已通过 strict 的 control，默认关闭）。
- 每个探针独立执行：
  1. `device_health()`：`adb -s 192.168.233.158:5555` 可用、`boot_id == 26dedf3e-08ea-45fa-84f7-a615a0c1101a`、
     `su -c id` 含 `uid=0`、`/proc/uptime` 可读。
  2. `adb push` ELF/plan/input 到独立目录 `/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v4`；
     run 脚本 `exec 0< /data/local/tmp/fsr4_npu/.devlock; flock -x 0; cd DEV_DIR; export LD_LIBRARY_PATH=...;
     timeout 30 ../xmnpu_kgraph_run --plan PLAN --elf-dir . --in-file ...:a --out-file ...:c; echo RUNNER_RC=$rc`；
     `sh -n` 本地检查脚本后再 push。
  3. `adb shell su -c "sh ..."`，检查 `RUNNER_RC=0`；pull 输出，逐字节对比 pinned expected
     （即 `out == in + 1.0`）；证据写 `artifacts/xmnpu/p2tmaloop_v4/evidence/`（runner txt、out bin、run sh、result.json）。
  4. 立即 `device_health()`；`_check_transition` 要求 boot_id 不变、uptime 单调不减、uid=0。
  5. 任一步失败：立即停止、**不重试**、不继续后续变体；保留设备目录现场 + 本地 evidence + `result.json`
     (`ok=false`, `failed_at`, `error`)；退出码 2。
- 运行前必须：① guard2 task-115 登记四个 ELF+plan strict PASS；② lead 明确窗口与允许的变体/顺序
  （单变体 cleanup2 或 `--all`）；③ 记录 pre/post boot_id/uptime/root 与输出 SHA，归档 evidence。
- 输出判定：cleanup2/static2/geom8/sync0 均为逐位 `out = in + 1.0`（f32 加 1.0；输入为 seed 生成的
  512×count f32）；任何字节差异按失败处理，不重试。

## 5. 失败处理与未决问题

- 若 v4 仍失败：先看 result.json / runner transcript / `failed_at`；**不得**在同窗口重试或继续试其他变体
  （除非 lead 批准），先离线对照 §2 判据矩阵：
  - cleanup2 PASS、geom8 PASS、static2/sync0 结果用于判定循环/sync/几何变量；
  - 若四个全 FAIL：BSS 假设被否证或另有 setup/ABI 问题（特别对比 `unaryABSFloat` 的 `.k_arg`
    4 项 vs v4 3 项、prologue 状态、`a00/a20` 偏移登记），需新设计而非重试。
- 已冻结的历史探针不可再跑：v1 `9f5e68ad…`/`3bc935fe…`、v2 `3c46ba06…`、v3 `7d922e37…`、
  gemm `9b1b771b…`/`cd80e326…`/`28336a29…`/`1a3cea75…`（均 0x80 BSS；其中 v3a 另有 cleanup 缺失）。
- gemm 探针是否也需重建为 0x20000 BSS 由 kc-guard2/lead 决定；本任务只负责 P-L2a。
- 未决：guard2 task-115 登记结果；lead 窗口；v4 是否验证根因；`.k_abi` dsmem/`.k_arg` slot 数差异
  （unary 4 项含 u32 slots4/5 vs v4 3 项含 u64 slot4）是否也影响；cleanup2 body 的 `602/06` 与
  unary control 的 `702/0a` ABS 是否应保留（当前 v4 仅验证 in+1.0，不含 ABS）。

## 6. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v4.py --emit
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v4.py         # 169 passed
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v4_device.py --check
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v4_device.py --check --all
# 仅在 guard2 登记 + lead 窗口后：
# tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v4_device.py --run --confirm-window --variants cleanup2
# tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v4_device.py --run --confirm-window --all
```

## 7. 真机结果（2026-12-23 10:30，lead 单次窗口）

- 命令：`tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v4_device.py --run --confirm-window`（默认仅 `cleanup2`）。
- 前置：guard strict PASS（含 REVIEWED 登记）、LOCAL PREFLIGHT PASS；health pre：boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime 456020.14、uid=0。
- 结果：**FAIL**。runner rc=8：
  `node n0 kernel=ProbeTmaLoopV4Cleanup2F32 shared=131072 ...`
  `LaunchGraphAsync=0 StreamSync=14 DeviceSync=14 (11.020 ms)`、无输出、`RUNNER_RC=8`。
- 设备健康：post 检查通过（boot_id 不变/uptime 增/uid=0），无重启。
- 结论与影响：
  1) `.bss=0x20000` 修复**未能**使 TMA 计数循环在真机运行；`.bss` 不是充分根因（loader launch 的
     `shared=131072` 与 `.bss` 无直接关系，且 232 个 device-PASS baseline ELF 也存在 `.bss=0` / ABI dsmem=128）。
  2) cleanup2 ELF `803393d3…` 与 plan `4721dc01…` 已进 guard `DEVICE_FAILED_*`；其余 3 个 v4 变体
     共享同骨架未跑，亦冻结（从 REVIEWED_P1/canonical 移除）。**禁止再运行 v4 任何变体**。
  3) 下一步（离线）：与 device-PASS 的 TileIR TMA 配方逐项对照：TileIR 用
     `a00 T=8` + `d60/01 b5l=4 low=0`（load wait），a20 后用 **`d60/01 b5l=7 low=0` + `d60/02 b5l=3 low=0`**
     完成 store；v4 用 `b5l=4 low=0x7000` 等 stock-unary 风格等待；且计数循环 `d02/13`+`d4c/02`
     与 TMA 的组合从未有真机 PASS 先例。新探针必须改走已验证的同步/TMA 配方或静态展开路线，
     不得复刻 v4 骨架。
- 备注：`control_unaryABSFloat.elf`（stock）在 v3a 窗口曾 PASS（1.018 ms），因此低层 TMA/sync
  并非全部失效；失败集中在“stock unary A/C 组合 + 自写计数循环/动态偏移/自写 a00 T 值”这一层。

## 8. static2 单窗口诊断（2026-12-23 10:53，lead）

- 10:46 为分离「计数循环」与「A/TMA setup」将 static2（`9d6c2735…` / plan `cc44a9c6…`）临时解冻，
  单次 `--variant static2 --run --confirm-window`；guard strict/local preflight 通过；health pre 正常
  （boot_id `26dedf3e…`、uptime 458074.88、uid=0）。
- 结果：**rc=0、无 stream/sync 错误、设备健康**，但输出错误：4096 B，got sha `fca7197b…`，
  want `a4618f45…`；内容 row0 全 1.0，row1 lanes 320..447 = 2.0，其余 1.0；输入无 1.0。
- 解读：Loop 不是唯一问题——去掉循环与 d4c 回边后仍无正确 load；A/SMEM 区域残留 128 lane 的 1.0
  （旧 SMEM 数据），其余被零填充。最可疑：P3 行=2 与 stock unary 8 行 setup（f00=0x1700c/A 8 行
  偏移 v0,v2..v8）几何不匹配；另外 v4 的 a00/a20 只做单行 T=4/5 + low=0x7000 等待，与 TileIR
  验证配方（a00 T=8、d60/01 b5l=4 low=0；store 用 b5l=7+b5l=3 low=0）不同。
- 冻结：static2 ELF/plan 已从 REVIEWED/baseline 移入 `DEVICE_FAILED_ELF_SHA256` /
  `DEVICE_FAILED_PLAN_SHA256`（`9d6c2735…`/`cc44a9c6…`）；geom8/sync0 仍冻结；test_xmnpu_guard 184/184 PASS。
- 后续：task-116（kc-asm）离线构建 static8（P3 行=8、8 行 setup、静态 8 行）验证几何假设，并逐词
  对照 stock 真 TMA-in-loop 内核（elf17/elf50/Softmax）给 loop8 候选；新探针换 v5 文件与 SHA，
  不复用 v4/v3a/P-G1 冻结骨架。
- 证据：`artifacts/xmnpu/p2tmaloop_v4/evidence/static2_result.json`（及 window 记录）。
