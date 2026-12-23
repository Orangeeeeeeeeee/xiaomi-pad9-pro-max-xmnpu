# P-L2a v3a：stock unary prologue + 2-desc A/C setup + 计数 TMA loop（离线候选）

日期：2026-12-22 20:45（未触设备；等待 kc-guard2 登记新 SHA 与 lead 窗口）

## 1. 背景与根因假设（v2a 设备全零）

v2a（ELF `artifacts/xmnpu/p2tmaloop_v2/probe_ProbeTmaLoopV2F32_54ec90b8d3.elf`, sha `54ec90b8…`）
于 2026-12-22 15:53 单次真机运行：LaunchGraph rc=0、StreamSync=0、输出 `c` 为 4096 个 `0x00`
（sqrt sha `ad7facb2…` = 全零；`changed_vs_0x55=4096` 只是 runner 以 0 初始化 c）。静态对比 stock
`unaryABSFloat`（elf56，144w）与 v2a（96w）发现差异：

1. **prologue/s10 不匹配（主假设）**：v2a 用 copyKernel prologue（w9 `s10 = -1` 服务 copyKernel 的
   早退条件链），但 unary 的 A/C setup 用 `d00/23 s22 low=0x100a` / `0x200a`（读 s10）来配置
   TMA descriptor；unary 自己的 prologue（w0..7）**不写 s10**（依赖硬件默认值，推测 0）。
2. **同步配方**：unary f00（low=0x1700c）配套 `d60/01 b5l=4 low=0x7000`（load/store wait），v2a 在 load
   后用 low=0、store 后用 low=0x7000；且 v2a 少了 unary 尾部 `d20 s0=0xf7; d00/20 s1 0x4000; s247=1`。
3. **参数布局**：unary `.k_arg=[0x0300,0x0302,0x0204,0x0205]`（2 TMA + 2 个 u32@slot4/5）；
   v2a 为 `[0x0300,0x0302,0x0304]`（2 TMA + 1 个 u64 count@slot4/5）。v3a 需要 u64 count 做 loop
   计数，故保留 3 参数；w6 `d00/20 s6 low=0x4005` 在 v3a 将读到 count 高 32 位=0（与 control 传
   `u32:0 u32:0` 等价）。

## 2. v3a 设计

新文件（未改 v2/v1）：`tools/xmnpu_p2_tmaloop_v3.py`、`tools/test_xmnpu_p2_tmaloop_v3.py`。

- words 0..7：**stock unaryABSFloat prologue 逐字**（含 `s5=0xf7`, `s6←[0x4005]`, `s247=6`，
  **不写 s10**）。
- word 8：copyKernel 的 `d02/13 s250,[0x6004]` 计数初值读取（替代 unary 的 d44 早退；word4/5 必须
  u64 count，count≥1）。
- words 9..33：stock unary A setup 逐字（c00 bind low=0x800/0x20800 + cfg + f00@29 low=0x1700c +
  同步；随后 `d60/01 b5l=7`）。
- 34：`d4c/06` start marker。
- 35..42：`movi_v v1=2; 602/33 r0 0x1100`（v0=4i），`v4=4i`，`v5=0x10000+4i`，`v6=0x800`，
  `v7=1.0f`。
- 43..53 loop：`a00 r1 low=0x04104000`（offset v4）→ `d60/01 b5l=4 low=0x7000` →
  `602/01 v1=v1+1.0` → `a20 r1 low=0x04105000`（offset v5）→ `d60/01 b5l=4 low=0x7000` →
  `602/14 v4+=v6`、`v5+=v6` → s12=s13=7 → `d02/13 s250,[0xc004]` → `d4c -10 → 43`。
- 54/55：`d60/01 b5l=7`、`d60/02 b5l=3`；56：end marker。
- 57..80：stock unary C setup 逐字（bind low=0x802/0x20802 + cfg + f10@78 low=0x100c + sync + cleanup@80）。
- 81：EXIT；82..95 NOP 对齐到 96 words/768B。
- ABI 与 stock unary 一致：sreg28/vreg10/dsmem128/control `0x2620`/mode `0x18`/info word2=7；
  `.k_arg=[0x0300,0x0302,0x0304]`（TMA A@0、TMA C@2、u64 count@4）。

## 3. 产物与 SHA256（2026-12-22 20:34 emit）

dir `artifacts/xmnpu/p2tmaloop_v3/`：

| 文件 | sha256 | 说明 |
|---|---|---|
| `probe_ProbeTmaLoopV3F32_7d922e373c.elf` | `7d922e373c318bdf05399d9911188f26605c76cfd63dd5acd846740b8e7b14ff` | 96w/2568B，kernel `ProbeTmaLoopV3F32` |
| `pl2a_tmaloop_v3.xkg` | `1355c70ce0bf8815dab7cd6f1e6f3d9bfa72efc6c5fd87bd933a1a1b0ba4f3ad` | 1 节点 n0；512×2 f32，args 2 TMA+u64:2，block512 dispatch1 |
| `pl2a_control_unary.xkg` | `701174712cf14a4d2d3b364f2e801d51677a47e1b505722403c2c63db2806fab` | **control**：stock unaryABSFloat 512×8 f32 abs |
| `control_unaryABSFloat.elf` | `9c2db8678723ce56385a8a8cdefd8475262022b8f275e7bc0b32291dfdec549a` | 与 stock `elf56_unaryABSFloat.elf` 逐字节相同（未修改） |
| `pl2a_tmaloop_v3.input.bin` / `.expected.bin` | 各 4096B | seed 20261222 random f32；expected = in+1.0（逐位） |
| `pl2a_unary.input.bin` / `.expected.bin` | 各 16384B | control input（含负数），expected = abs |
| `meta.json` | — | ELF/plan/input/expected/control sha 与 args |

`pl2a_tmaloop_v3.xkg` 节点：
```
node n0 probe_ProbeTmaLoopV3F32_7d922e373c.elf ProbeTmaLoopV3F32 \
  arg=tma:a:3:0:512,2,1:512,2,1,1:512,2,1,1 \
  arg=tma:c:3:1:512,2,1:512,2,1,1:512,2,1,1 arg=u64:2 \
  block=512 dispatch=1 traversal=0 shared=0x20000
```

control 节点：
```
node u0 control_unaryABSFloat.elf unaryABSFloat \
  arg=tma:ua:3:0:512,8,1:512,8,1,1:512,8,1,1 \
  arg=tma:uc:3:1:512,8,1:512,8,1,1:512,8,1,1 arg=u32:0 arg=u32:0 \
  block=512 dispatch=1 traversal=0 shared=0x20000
```

## 4. 本地验证

命令：`tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v3.py`
结果：**95 PASS / 0 FAIL**。

- 结构：96w/128B 对齐、words0..7 stock unary prologue 逐字、无 s10=-1、word8 count read、A setup
  byte-exact、loop 43..53 全字匹配、两处 low0x7000 sync、无 low=0/b5l=1 sync、两 marker@34/56 且前有
  stock sync7/sync3、C setup byte-exact、EXIT@81、无 d44/d54。
- 负例：修改 prologue/count/A bind/f00/marker/a00/sync/a20/count tail/back-edge/C bind/EXIT/A setup/
  删除 loop add/删除 v4 推进/插入 marker/插入 low=0 wait/换 copyKernel prologue 均被 reject。
- 仿真：count=1,2,3,4,8 的 `x+1.0` 逐位一致；`interpret_elf` 与生成器/结构一致；ELF 确定性。
- emit：候选/control 文件齐全；control ELF 与 stock 逐字节一致；control expected=abs(input)。
- guard：
  - 候选 ELF `--lax`：**PASS**（errors=0，warnings=12：2×d4c/06 `ISA_CTRL_UNVERIFIED` + 10×d60 sync
    `ISA_SYNC_UNVERIFIED`；**没有 f10 ISA_UNKNOWN_OP**；infos=1）。strict 仍 12 errors（新 SHA 未登记）。
  - control plan：`guard.py plan --summary --elf-root artifacts/xmnpu/p2tmaloop_v3 pl2a_control_unary.xkg`
    **strict PASS**（baseline sha256 9c2db867…，waived=1026）。
  - 候选 plan strict 目前 FAIL（等 kc-guard2 审核登记新 SHA + 模板/计划契约）；**未登记/未放行前禁止真机**。

## 5. 未验证假设与风险

1. 硬件默认 s10=0 且 unary prologue 不写 s10 可被 unary A/C setup 正确使用（v2a 失败主因假设）。
2. unary prologue w6 `d00/20 s6 0x4005` 读取 slot5=count 高字 0 对 loop 无副作用（stock unary 的两个
   u32 参数在 control 中均为 0）。
3. P3 高度=2（与 count 一致）在 dispatch=1 的 box 512×2 有效；此前 multiblock 笔记中 P3[1]=1 只针对
   dispatch=R 的多 block 分工，stock unary 512×R 是 dispatch=1 多行 box。
4. loop 内两次 low=0x7000 sync（load wait 与 store drain）比 stock unary 略保守，允许叠加。
5. 不带 d44 早退，count 必须 ≥1（当前 count=2）；plan guard 必须强制 `count==2/TMA rows==2`。
6. 所有真机执行需 lead 单次窗口 + kc-guard2 登记新 SHA；失败（输出!=expected/超时/健康异常）立即停止。

## 6. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v3.py --emit
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v3.py
tools/mlvenv/bin/python tools/xmnpu_guard.py elf --lax artifacts/xmnpu/p2tmaloop_v3/probe_ProbeTmaLoopV3F32_7d922e373c.elf
tools/mlvenv/bin/python tools/xmnpu_guard.py plan --lax --elf-root artifacts/xmnpu/p2tmaloop_v3 artifacts/xmnpu/p2tmaloop_v3/pl2a_tmaloop_v3.xkg
```

## 7. 真机单次脚本（待 guard2 + lead 放行）

`tools/xmnpu_p2_tmaloop_v3_device.py`：

- `--check`（默认）：不触 adb；校验候选/control SHA、ELF/word/plan 结构、numpy 仿真、plan 文本等于
  `gen_plan/gen_control_plan`、control ELF 与 stock unaryABSFloat 逐字节一致、expected==abs/in+1、
  guard strict（候选 + control）。2026-12-22 21:01 本地结果：仅候选 guard strict **12 errors**（等待
  kc-guard2 登记新 SHA `7d922e37…`），其余结构/sha/仿真/control guard 全 PASS。
- `--run --confirm-window`：先做同一 local preflight，要求当前设备 boot_id ==
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；默认 **先跑 control（stock unaryABSFloat 512x8 f32,
  in→abs(in), 16384B）再跑候选**（`--without-control` 可关闭）。每步独立持 `.devlock` flock、`timeout 30`、
  独立前/后 `boot_id`/uptime/uid=0 健康检查；任一步失败立即停止、不重试；输出逐字节 == expected；
  证据（结果 json、out.bin、runner 文本、wrapper 脚本）写到 `artifacts/xmnpu/p2tmaloop_v3/evidence/`。
- 21:20/21:30 guard.py 已登记 `7d922e37…`（`tma_loop_v3a` 精确 SHA 结构契约）；21:33 重跑 `--check`
  **全 PASS**：候选 plan strict PASS（waived=12），control plan strict PASS（waived=1026）。
  wrapper 使用各自 plan 的 buffer 名（候选 `a/c`，control `ua/uc`）；`--run` 仍必须等 lead 单次窗口。

## 8. 单次真机窗口结果（2026-12-22 21:50，lead 批准；失败，未重试）

- 前置：`tools/test_xmnpu_p2_tmaloop_v3.py` **95 PASS / 0 FAIL**；`--check` **LOCAL PREFLIGHT PASS**。
- 执行：`tools/xmnpu_p2_tmaloop_v3_device.py --run --confirm-window`，顺序 control → 候选，各一次。
- **control（stock unaryABSFloat）PASS**：rc=0，`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`
  （1.018 ms），out 16384B sha256
  `3096eda7b0ea58d1f23e9f0e5feea1426145ec151152a4eb6eef965ce84a2fa6` == expected 逐字节；
  health 410391.00→410391.38，boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变，uid=0。
- **候选 FAIL（仅此一次）**：runner **rc=8**；module load/GetFunction/AddKernelNode/Instantiate 均 0，
  `LaunchGraphAsync=0`，随后 `StreamSync=14 DeviceSync=14 (12.070 ms)`，`graph-launch ... FAILED`，
  `graph run failed rc=8`；未产生候选输出（脚本在 runner rc!=0 处停止，未 pull）。
- 失败后只读健康检查：adb device 在线，boot_id 不变，uptime 410471.51（单调），uid=0。
- 证据：`artifacts/xmnpu/p2tmaloop_v3/evidence/result.json`（含完整 runner 文本与 health）、
  `ctrl_out.bin`（16384B == expected）、`ctrl_run.sh`、`ctrl_runner.txt`。无 `cand_out.bin`。
- 结论：control 证明 stock unary setup/ABI/TMA/runner 正常；失败发生在候选内核执行期
  （StreamSync=14，非静默全零）。失败已立即停止、未重试、未再做任何 NPU 操作。
