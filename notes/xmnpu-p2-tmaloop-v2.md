# P-L2a v2a：2-desc stock-unary A/C setup + 计数循环（task-87 / task-93）

状态：**本地预检通过，真机未跑（等待 lead 单次窗口 + kc-guard2 审核新 sha）**。
2026-12-22 14:38 落盘；只新增文件，未改 kc-elem 的 `xmnpu_p2_probes.py`、未改冻结的
`xmnpu_p2_tmaloop.py` / `p2tmaloop` 旧产物，未触设备。

## 1. 文件与哈希

- 生成器/结构检查/仿真/plan：`tools/xmnpu_p2_tmaloop_v2.py`
- 本地测试：`tools/test_xmnpu_p2_tmaloop_v2.py` → `passed=77 failed=0`（修复 P3 后）
- 产物目录：`artifacts/xmnpu/p2tmaloop_v2/`
  - `probe_ProbeTmaLoopV2F32_3c46ba0604.elf`
    sha256 `3c46ba060427d2ebeee44f8611b449e55668f7cd5e821c25a3aada52a25a49fb`
    （2568 B；96 words 文本 = 768 B；16-word 对齐）
  - `pl2a_tmaloop_v2.xkg`
    sha256 `cbfbe116d4230036995bf8abe9a3e0860639563616c228e08fed5f31510887e6`（P3 修复后）
  - `pl2a_tmaloop_v2.input.bin` / `.expected.bin`（2×512 f32，seed 20261222，各 4096 B）
  - `meta.json`

命令：
```
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v2.py --emit
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v2.py
tools/mlvenv/bin/python tools/xmnpu_guard.py elf --lax --json <elf>   # ok=True, 3 WARN
tools/mlvenv/bin/python tools/xmnpu_guard.py elf --json <elf>         # strict FAIL 13 errors，需新 sha review/waiver
tools/mlvenv/bin/python tools/xmnpu_guard.py plan <xkg> --json        # 同上（继承 ELF 3 类）
```

## 2. 内核构造（96 words）

- **0..14**：copyKernel stock prologue（count u64@slot4；`d02/13 0x6004` 初读）。
- **15**：`d44/02`（s247 条件，PC 基址）早退 → idx87（stock C cleanup `d00/21 0xf7`）→ EXIT；实测 disp=+72。
- **16..40**：**unaryABSFloat stock A setup 原字复制**（`elf56_unaryABSFloat.elf` words 9..33）：
  `c00/50 s12 0x800` + `c00/20 v0 0x20800` bind、A cfg、`f00@idx36 low=0x1700c`、stock syncs、
  `d00/21 s247 0x50f7@idx38`、末尾 `d60/01 b5l=7@idx40`。
- **41**：`d4c/06` body-start（紧邻 stock sync7）。
- **42..49**：循环外初始化：`v0=4i`（`movi_v(1,2); 602/33`）、`v4=4i`（A 行偏移）、
  `v5=0x10000+4i`（C 行偏移，沿用 unary C body 的 0x10000 base）、`v6=0x800` 步长、`v7=1.0f`。
- **50..60**：计数循环（`loop` 标签 idx50）：
  - 50 `a00` f32，T=4（偏移 v4），reg=v1，A 窗口
  - 51 `d60/01 b5l=4 low=0` load wait
  - 52 `602/01` f32 `v1 = v1 + v7`
  - 53 `a20` f32，T=5（偏移 v5），reg=v1，C 窗口
  - 54 `d60/01 b5l=4 low=0x7000` store sync（unary stock 行间同步字形）
  - 55/56 `602/14` int ADDC：v4/v5 += v6（每轮 +2048 B）
  - 57/58 `movi_s_short s12=7, s13=7`
  - 59 `d02/13 0xc004`
  - 60 `d4c/02` 回跳 idx50（低 20 位有符号 -10 = 0xFFFF6）
  - 循环内**无** `b5l=1` sync、**无** f00/f10、**无** d4c/06。
- **61/62**：循环后 `SYNC7(1,0,0,7)` + `SYNC3(2,0,0,3)`。
- **63**：`d4c/06` body-end（紧邻 sync3）。
- **64..87**：**unaryABSFloat stock C setup 原字复制**（words 106..129）：`c00/50 s12 0x802` +
  `c00/20 v1 0x20802`、C cfg、`f10@idx85 low=0x100c`、sync3、`d00/21 s247 0xf7@idx87`。
- **88**：EXIT；**89..95**：NOP 填充到 96 words（16-word 对齐）。
- ABI：`make_abi(32,16,128,control_raw=0x2630,mode_raw=0x18)`；info word2=7；
  `.k_arg = [0x0300,0x0302,0x0304]`（TMA A@slot0，TMA C@slot2，u64 count@slot4）。
- plan：两个 TMA（gid0/1）+ `arg=u64:2`；`p1=512,2,1; p2=512,2,1,1; **p3=512,2,1,1（box 高度=count）**`；
  `block=512 dispatch=1 traversal=0 shared=0x20000`；语义模型 `out[r,i]=f32(in[r,i]+1.0)`。

## 3. 本地验证（74 checks PASS）

- 逐字索引/ABI/arg/info/文本 96 词；A/C setup 与 stock unary 逐字一致；f00 仅 idx36（循环外）、
  f10 仅 idx85（循环外）；a00/a20 仅循环内；d02/13 计数更新唯一；d4c 回跳 idx50；d44 早退 idx87。
- 负例：改 a00/a20 偏移、注入第三枚 d4c/06、破坏 f00/f10、改回跳/早退位移、插 b5l=1 sync、删 EXIT，
  均被 `check_words` 拒绝。
- ELF parse：单 kernel、文本 768 B、abi/info/arg 字节正确、ELF 2568 B、sha 匹配。
- numpy 语义仿真 count=1,2,3,4,8 逐位 `(x+1)`；count=9 拒绝；篡改 ELF 拒绝。
- plan 结构检查通过（node/2 TMA/arg/box；P3 高度=count=2 且 count=1/3 负例检查）；artifact 重建一致。

## 4. guard 现状（待 kc-guard2 审核登记新 sha `3c46ba06…`）

`elf --lax`：`ok=True`，2 类 WARN；`elf --json`（strict）与 `plan --json`：`ok=False`，
12 errors（kc-guard2 复核指出 `C_SETUP_WORDS[21]` 原误写为 `0x0F1000000000100C`，已按 stock
`elf56_unaryABSFloat` word127 逐字修正为 `0xF10000000000100C`，原 `ISA_UNKNOWN_OP op=0xf1` 消失）：
1. `ISA_SYNC_UNVERIFIED` count=10（补丁是 A/C stock setup 内的 d60 变体 + 本循环
   `d60/01 b5l=4 low=0` 与 `low=0x7000`；guard 当前只 verified `(d60,01,0,0,1)`）
2. `ISA_CTRL_UNVERIFIED` count=2（两枚固定 `d4c/06` @idx41/63；均在 stock 邻域：idx41 前为 sync7，idx63 前为 sync3）
3. C setup 中 idx85 仍为 stock f10 触发字 `0xF10000000000100C`（正确解码为 op=0xf10，不能删）。

契约草案见 `tools/xmnpu_p2_tmaloop_v2.py:TMA_LOOP_V2_CONTRACT`。允许位置仅限：
- stock A setup idx16..40（逐字）、stock C setup idx64..87（逐字）；
- 循环 idx50..60（仅 a00/sync4/f32 add/a20/sync4 0x7000/2×int add/s12/s13/d02/13/d4c）；
- 两枚 d4c/06（idx41、idx63）、早退 d44（idx15）；
- 负例：额外 d4c/06、f00/f10 入循环、a00/a20 出循环、b5l=1 sync、改 stock setup、改回跳/早退目标。

## 5. 未决 / 真机前

- 待 lead 安排单次真机窗口；待 kc-guard2 审核并登记新 sha（或告知契约需改处）。
- 真机预期：`RUNNER_RC=0`, StreamSync=0/DeviceSync=0；输出 c 4096 B 非零、两行不同、
  逐位 `f32(a+1.0)`（与 expected.bin 比对）。若失败立即停、离线分析，不改冻结旧文件。
- 未验证假设：unary A/C stock setup 在 copyKernel prologue 之后仍自洽（未借用 unary 0..8 prologue 的 s0/s1 等初值）；
  C 窗口 base 0x10000；a00/a20 仅靠偏移 vreg 逐轮取行；TMA 计数循环内 a00/a20 不自动推进全局坐标。

## 6. 真机单次脚本（已备，未执行）

- 新文件 `tools/xmnpu_p2_tmaloop_v2_device.py`（不改 v1 脚本/冻结目录）：
  - 默认 `--check` 只做本地预检：ELF/plan/input/expected sha256、2568B/96 words、`check_words`、
    numpy 仿真 == `input + 1.0` == expected.bin、`xmnpu_guard.py plan` strict。
  - `--run` 还需显式 `--confirm-window`（guard 登记 + lead 窗口确认后）；不满足时拒绝。
  - 设备目录 `/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v2`（新目录，不覆盖 v1）；
    设备端 wrapper 持 `/data/local/tmp/fsr4_npu/.devlock`、`timeout 30`、单次 runner。
  - 推送 ELF + `pl2a_tmaloop_v2.xkg` + `a.bin`；拉回 `c.bin` 后校验 4096B、逐字节
    `out == float32(in + 1.0)` 且 `out == expected.bin`；前后 `boot_id/uptime/su -c id` 健康检查，
    任一异常（超时/非零退出/健康变化/sha 变化）即停在 result.json，不重试。
- 当前 `--check` 如实报 `guard strict preflight FAIL`（12 errors 同上）；等 kc-guard2 登记新 sha
  `3c46ba06…` 后重跑 `--check` 应 PASS，再由 lead 放行执行一次。
- 契约注意（kc-ir 复核）：`count` 仅 u64@slot4 且生成器限制 `1..8`（count=0 未定义，不应生成）；
  C 窗口覆盖 `0x10000..0x14000`（8 行行首 0x10000..0x13800，每行 0x800 B）。

## 7. TMA P3 几何修复（2026-12-22 15:45，lead task-94 发现）

- **问题**：股票 `unaryABSFloat` 8 行 tile 实测启动 `--arg tma:A:3:0:512x8` / `C:...:1:512x8`
  （`artifacts/xmnpu/tile/probes/unary_test.py`）；`parse_param` 的 `WxR` 简写设
  `p1=[W,R,1], p2=[W,R,1,1], p3=[W,R,1,1]`（box 高度=R 行）。v2a 的 96-word ELF 不变，
  但最初 plan 写死 `P3=512,1,1,1`（box 高度 1 行），只 load/store 第 0 行（2048 B），
  第 2 行读未装载 SMEM/store 越出 box → 真机必 FAIL。此前 `--check` 能过，是因为
  guard 的 `_tma_loop_v2a_plan_node_check` 当时把 P3 错误地写死为 `[512,1,1,1]`（与 TileIR v1
  的 dispatch=rows、每 block 1 行协议混用）；**不是 runner 特性问题**。`arg=tma` 确实由
  `xmnpu_kgraph_run.cpp`/`xmnpu_elf_run.cpp` 解析为 64B xparam type1、params 送入节点。
- **修复**：`gen_plan()` 改 `p3="%d,%d,1,1"%(512,count)`；count=2 时两条 TMA 均
  `512,2,1:512,2,1,1:512,2,1,1`。ELF sha 仍 `3c46ba06…`；新 plan sha
  `cbfbe116d4230036995bf8abe9a3e0860639563616c228e08fed5f31510887e6`。
  本地 `test_xmnpu_p2_tmaloop_v2.py` 77/77 PASS（含 `P3 height=count` 断言/count=1,3 检查）。
  `xmnpu_p2_tmaloop_v2_device.py` 的 `PLAN_SHA256` 已同步。
- **guard**：需 kc-guard2 更新 `PLAN_TMA_LOOP_V2A_SHA256` 为 `cbfbe116…` 并允许
  `P3=[512,count,1,1]`（现 guard 仍会 FAIL 旧 P3 期望；未获其登记+lead 再次确认前不触设备）。
- **预期（§6 单次真机）**：两行输出 `out[0:512]=f32(in[0:512]+1.0)` 与
  `out[512:1024]=f32(in[512:1024]+1.0)`（两行均非零/不同），共 4096 B，逐字节等于
  `expected.bin`（sha `26df46c0…`）；若输出仅第 0 行正确/第 2 行零或旧值，即为 TMA box
  高度/行偏移约定仍有问题，立即停并离线分析。
