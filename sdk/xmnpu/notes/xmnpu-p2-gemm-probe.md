# P2 P-G1：aluLoop 骨架 SMEM 动态偏移/外积累加探针（gemm_v1 前哨）

日期：2026-12-22 21:48 起草；2026-12-23 08:25 更新真机单次结果（count=1 FAIL，冻结；未跑 count2/3）
任务：task-103（owner kc-elem；本地/真机窗口/冻结请求完成，标 complete）
写范围：`tools/xmnpu_p2_gemm_probe.py`、`tools/test_xmnpu_p2_gemm_probe.py`、
`tools/xmnpu_p2_gemm_probe_device.py`、`artifacts/xmnpu/p2gemm/`、本文件
（及 `notes/xmnpu-p2-reduce-gemm-design.md` / `notes/xmnpu-toolchain-status.md` 的状态更新）。
未改 `xmnpu_guard.py` / `xmnpu_preflight.py` / GC / v1/v2/v3 任何文件。

## 0. 结论速览（当前）
- 探针生成器/本地校验器/真机 runner 已完成，单 kernel 96 words / 2560B ELF。
- 本地测试 **119/119 PASS**（结构逐字 + 25 项负例 + stock 字节复用 + ELF/plan/input/expected SHA + numpy 语义 + 合成边界 + plan→count 精确绑定 + runner 门禁静态/模拟）。
- **静态门已通过**：kc-guard2 已正式入册（`notes/xmnpu-guard.md §9.45`、`notes/xmnpu-p2-gemm-audit.md`；
  精确 ELF SHA `9b1b771b…` + count1/2/3 plan SHA↔count 绑定（non-waivable）；guard 184/184、preflight 65/65、
  QA 26/26，`--check` → `LOCAL PREFLIGHT PASS`）。执行前复验（2026-12-23 08:13–08:14）同样 PASS，
  日志 `artifacts/xmnpu/p2gemm/evidence/check_pass_pre_window.log`；guard/notes 未变（sha `9f1e2a78…`/`e7154932…`）。
- **真机结果（2026-12-23 08:14:15–08:14:20，lead 批准仅 count=1 单次窗口）**：**FAIL**。
  runner `rc=8`，`LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 (3806.604 ms)`，`graph run FAILED`；
  无输出生成/未做比对（match n/a）；adb 封装耗时 3.92s。使用 ELF `9b1b771b…` + count1 plan `463ccf1e…`，
  DEV_DIR `/data/local/tmp/fsr4_npu/xmnpu/p2gemm`、`.devlock`/flock、timeout 30；**失败即停、未重试、count2/3 未跑**。
  设备健康（前后 boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变、uptime 447829.41→447833.72、`su -c id` uid=0）。
  证据：`artifacts/xmnpu/p2gemm/evidence/result.json`（sha `db1facb7…`）等（§8）。
  → 已请 kc-guard2 冻结该 ELF + count1 plan（并建议共享同一 ELF 的 count2/3 plan 一并冻结）；
  **该 ELF/plan 不再复用**。共享 stock-unary+TMA 计数循环骨架与 v3a FAIL 同源风险仍未解，
  需离线根因/无回边静态展开对照（需新 ELF/plan、guard 登记与新窗口批准，不得自行触设备）。

## 1. 问题（P-G1 / gemm_v1 前哨）
P-L2a v3a（kc-asm）在验证「stock unary prologue + 2-desc A/C setup + 计数 TMA loop」能否跑通；
本探针在同骨架中第一次引入 **动态 SMEM 偏移 + f32 乘/加外积累加**，回答：
1. 循环外静态 TMA 一次装载多行（A box 512×4 f32）后，循环内 `a00` 能否用 **per-lane 偏移 vreg**
   选 B 行（`v4 = 0x800 + 4i + 0x800*k`）？
2. 同一 SMEM 窗口能否用 **uniform 偏移 vreg**（所有 lane 同值 `v5 = 4k`）读取广播标量 a[k]？
3. 计数循环内 `f32 MUL → f32 ADD`（两次舍入，非 FMA）与统一偏移步进（`v4+=0x800`、`v5+=4`）
   是否按 count 次精确执行，循环后 `a20` 存累加到 C 窗口并由 stock C setup/f10 写回？
若 PASS：gemm_v1 可用「静态装载 A/B 行 + 循环内 ALU 外积/点积 + 动态偏移」实现 K-loop；若 FAIL 则记录
负结果并转静态展开/row_fallback/stock 1x1 conv 混合等替代（见设计 §3.6）。

## 2. 内核设计（96 words / 768B text / 2560B ELF）
- 名称：`ProbeGemmOuterF32`；module `probe_p2_gemm.mida`；ABI/INFO 与 P-L2a v3a 相同：
  `make_abi(28,10,128,control_raw=0x2620,mode_raw=0x18)` bytes `1c0a00012026000018000000`；
  `make_info(7)`；`arg_raw [0x0300,0x0302,0x0304]` bytes `000302030403`
  = TMA A@slot0/gid0、TMA C@slot2/gid1、u64 count@slot4。
- 字节复用（已验证与 stock `elf56_unaryABSFloat.elf` 逐字相等）：
  - words 0..7 = stock unary words 0..7（UNARY_PROLOGUE_WORDS；s10 保持默认，不撞 v2a 的 copyKernel prologue）；
  - word 8 = `0xD02FAF1300006004`（d02/13 s250,[0x6004] 读 u64 count，替换 stock d44 early-exit）；
  - words 9..33 = stock unary A setup（A_SETUP_WORDS：bind A@slot0 `c00/50 low=0x800` + `c00/20 low=0x20800`、
    f00@word29、sync、cleanup、sync7@33）；
  - words 61..84 = stock unary C setup（C_SETUP_WORDS = stock words 106..129：bind C@slot2 low `0x802/0x20802`、f10@word82、
    sync3、cleanup）。
- TMA 几何（plan 中显式 P1/P2/P3）：
  - A：`512,4,1` / `512,4,1,1` / `512,4,1,1` → 8192B；SMEM A 窗口 0x0000，行 0..3 位于 0x0000/0x0800/0x1000/0x1800；
  - C：`512,1,1` / `512,1,1,1` / `512,1,1,1` → 2048B；SMEM C 窗口 0x10000（stock unary body 的 C 偏移）。
- 寄存器/偏移约定（v0..v9 可用，ABI vreg=10）：
  - v0 = 4*i（`movi_v(1,2)` + `602/33 0x1100 reg=0`，stock unary word35/36 配方；随后 v1 才清零为 acc）；
  - v1 = 累加器，初始 `+0.0f`（`movi_v(1,0)`）；
  - v2 = B 行装载目的（a00 T=4 reg=2）；v3 = 广播 a 装载目的（a00 T=5 reg=3）；
  - v4 = 0x800 + 4i（B 当前行 SMEM 字节偏移；`movi_v(4,0x800)` + int add `v4 = v0 + v4`）；
  - v5 = 0（均匀广播偏移；`movi_v(5,0)`；每轮 `v5 += v7`）；
  - v6 = 0x800 行步长；v7 = 4 广播字节步长；v8 = 0x10000 + 4i（C 行偏移；`movi_v(8,0x10000)`+int add）。
- 字区间：
  | words | 内容 |
  |---|---|
  | 0..7 | stock unary prologue（逐字） |
  | 8 | count read `0xD02FAF1300006004` |
  | 9..33 | stock A setup（逐字）；word33 sync7 |
  | 34 | `D4C06_WORD = 0xD4C00F0600000000` body marker |
  | 35..44 | init：`movi_v(1,2)`、`602/33 0x1100 reg0`、`movi_v(4,0x800)`、int add v4=v0+v4、`movi_v(5,0)`、`movi_v(8,0x10000)`、int add v8=v0+v8、`movi_v(6,0x800)`、`movi_v(7,4)`、`movi_v(1,0)` |
  | 45..55 | loop：45 `a00 T=4 reg=2 low=0x04104000`（B 行）；46 `a00 T=5 reg=3 low=0x04105000`（广播 a）；47 `sync(0x01,0x7000,0,4)`；48 f32 MUL `v2=v2*v3`（`602/00`→`0x60202F0000003102`）；49 f32 ADD `v1=v1+v2`（`602/01`→`0x60201F0100002101`）；50 int add `v4+=v6`；51 int add `v5+=v7`；52 `movi_s_short(12,7)`；53 `movi_s_short(13,7)`；54 `d02/13 0xC004`（`0xD02FAF130000C004`）；55 `d4c/02` 回跳 45（`base=pc`，disp=-10） |
  | 56..60 | `a20 T=8 reg=1 low=0x04108000` 存累加行；57 `sync(0x01,0x7000,0,4)`；58 sync7（`0xD600070100000000`）；59 sync3（`0xD600030200000000`）；60 `D4C06_WORD` |
  | 61..84 | stock C setup（逐字） |
  | 85 | EXIT |
  | 86..95 | NOP padding（16-word 对齐） |
- 依据：stock unary body 行 0..8 用 `a00 T=k reg=k` 从偏移 `0x800*k+4i` 读行（words 37..58），C 行用 `T=9/1` + 偏移
  `0x10000+4i` 存（words 59..98）；本探针把 B 行/广播/C 偏移放在 v4/v5/v8，T 选偏移 vreg（v4/v5/v8），目的/源 vreg 独立
  （v2/v3/v1）。`a00/a20` low 公式沿用 `(b3<<24)|(0x10<<16)|((0x100+T)<<12)`：T=4→0x04104000、T=5→0x04105000、T=8→0x04108000。

### 2.1 语义（非 FMA，两次舍入）
```
acc = +0.0f
for k in range(count):        # count 1..3
    acc = rn(acc + rn(x[0,k] * x[1+k, i]))    # a[k] = x[0,k]; B[k,i] = x[1+k,i]
out[i] = acc
```
- count=1 时 `rn(+0.0 + rn(a0*B0))` 与 FMA 参考 `rn(0 + a0*B0)` 逐位相等（0 加不改变舍入结果；含 -0 情形见测试）；
  count=2/3 时非 FMA 与 FMA 参考在输入中确实不同（本地测试断言，避免探针无法区分舍入模式）。
- 输入（固定 seed 20261222 + 显式边界覆盖）：`x[0,0:3] = [-1.5, 0.75, 2.0]`；`x[1,0] = -0.0`；
  `x[1,1] = 1e20`；`x[2,2] = -2.5`；`x[3,3] = 1e-30`；其余 random normal f32。
- 输出 512 f32 = 2048B；输入 4×512 f32 = 8192B。

## 3. 本地验证（119/119 PASS）
命令：
```
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_probe.py --emit
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_probe.py
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_probe_device.py --dry-run
```
（依赖解耦：生成器 `tools/xmnpu_p2_gemm_probe.py` 已**冻结** stock unary 切片/ABI/INFO/ARG 字节常量，
不再 import `xmnpu_p2_tmaloop_v2/v3`；测试用 stock ELF 逐字复核；产物 SHA 不变。）
测试覆盖（`tools/test_xmnpu_p2_gemm_probe.py`）：
- 逐字结构 + 25 项负例（改 prologue/count/A setup/marker/ramp/a00(B,A)/sync low/mul↔add/step/count update/
  backedge/a20/sync7/sync3/suffix marker/C setup/EXIT/padding/extra d44/extra a20/sync b5l=1）全部可检出；
- stock 复用：words 0..7 == stock[0..7]、words 9..34 == stock[9..34]、words 61..85 == stock[106..130]；
  stock ramp/行偏移/C 窗口模式核对；stock 文件含 57 kernels（按名字取 unaryABSFloat）；
- ELF：确定性、SHA、2560B、kernel/arg/ABI/INFO、文本篡改可检出；
- numpy 语义：count 1/2/3 两两不同、count=1 与 FMA 相等、count=2/3 与 FMA 不同、逐 lane 手动参考、
  +0/-0 边界（`-0.0*1.0` 与 `+0.0 + -0.0` 结果为 `+0.0` 位型 0x00000000）、大有限数、count/shape 越界报错；
- plan 文本（5 行：2 注释 + 2 buf + 1 node）；args/TMA 几何/launch 字段；count 0/4 拒绝；
- 临时目录 emit 完整文件/哈希/meta；仓库 artifacts 与重新生成一致；
- 新增 `test_plan_count_binding`：每 count 的 plan SHA/expected SHA/文件名/meta 一一绑定（`bundle.planK.only_count`、
  三 plan/三 expected/三输出互异、contract sha256 表、冻结常量、runner 常量一致），guard allowlist 可直接用
  `GEMM_PROBE_CONTRACT["sha256"]`；对应关系：
  | count | plan file | plan sha256 | expected sha256 |
  |---|---|---|---|
  | 1 | `gemm_probe_count1.xkg` | `463ccf1e…3957e` | `ecf96604…d1456` |
  | 2 | `gemm_probe_count2.xkg` | `7749646a…6ca6bb0` | `65a30833…95a281` |
  | 3 | `gemm_probe_count3.xkg` | `29fbb9ae…a5f51a` | `4aee5fde…36bd6e3` |
- 新增 `test_edge_semantics`（不改产物）：精确抵消 1e20+(-1e20)→+0.0；顺序舍入 `(1e8+1)+1→1e8` 且 ≠ 1e8+2（f64 口径）；
  下溢到 0 与最小 subnormal 保留（1e-20*1e-25→1.4e-45，finite/非零）；上溢 inf 传播；`-0.0` 累加得 `+0.0`；
  `inf*0→NaN`；合成随机 count=2 与真 FMA 参考不同（两次舍入判别）；4 种错误 shape 拒绝；
- 新增 `test_device_script_static`：runner 常量（DEV_DIR/DEV_LOCK/TIMEOUT=30/BOOT_ID/COUNTS/EVIDENCE_DIR=`artifacts/xmnpu/p2gemm/evidence`）、
  3 个 run 脚本门禁逐条（`exec 0<.devlock`、`flock -x 0`、`timeout 30 ../xmnpu_kgraph_run`、`--plan countK --elf-dir .`、
  `--in-file inp:...`、`--out-file out:out_countK.bin`、`LD_LIBRARY_PATH`、`echo RUNNER_RC=$rc`）与
  mock 门禁：guard/preflight 均 PASS 时 `local_preflight()==[]`（确认入册后 `--check` 即可过），
  guard 或 preflight 任一 FAIL 时被拦截；真实当前 problems 仅剩 3 条 `guard strict plan countK FAIL`（`device.only_enrollment_pending`）。

### 3.1 产物与 SHA-256（`artifacts/xmnpu/p2gemm/`）
| 文件 | bytes | sha256 |
|---|---|---|
| `probe_ProbeGemmOuterF32_9b1b771b76.elf` | 2560 | `9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66` |
| `gemm_probe.input.bin` | 8192 | `ff2f8304bf966831b1330f5fa030d98edcae5bc7eb22aa183b6dd3f6a00d2a5d` |
| `gemm_probe_count1.xkg` (u64:1) | - | `463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e` |
| `gemm_probe_count2.xkg` (u64:2) | - | `7749646ab110916ba49db4c3dc8deb1a53119e464022c2dfb048bd1e26ca6bb0` |
| `gemm_probe_count3.xkg` (u64:3) | - | `29fbb9aea52ea4c7ec17b4898907000740a6091f7821e5c20e116c3a2ea5f51a` |
| `gemm_probe_count1.expected.bin` | 2048 | `ecf96604bf3b26f17668581564f3b578be78744fd537601fbbdccd0bb96d1456` |
| `gemm_probe_count2.expected.bin` | 2048 | `65a308335c41f1347902bf27ec910d58cbf7a23aeacef66589f3a57dbf95a281` |
| `gemm_probe_count3.expected.bin` | 2048 | `4aee5fdee14c5c66a17f6d99f23f2d1d94615b81da438aad4386d100e36bd6e3` |

plan 节点行（count 变量 `u64:K`）：
```
node n0 probe_ProbeGemmOuterF32_9b1b771b76.elf ProbeGemmOuterF32 \
  arg=tma:inp:3:0:512,4,1:512,4,1,1:512,4,1,1 \
  arg=tma:out:3:1:512,1,1:512,1,1,1:512,1,1,1 \
  arg=u64:K block=512 dispatch=1 traversal=0 shared=0x20000
```
buffers：`buf inp 8192 zero`、`buf out 2048 zero`。

### 3.2 静态门（已入册并 PASS）
- 入册前（历史）：`guard.py` strict 12 errors/plan、`preflight --allow-waiver` 24 errors（stock A_SETUP 的
  `D600010200000000` 与 `D4C06` marker 在未登记 ELF 上的通用解码缺口）。
- kc-guard2 正式入册后（`notes/xmnpu-guard.md §9.45`、`notes/xmnpu-p2-gemm-audit.md`）：精确 ELF SHA
  `9b1b771b…` 结构契约 + count1/2/3 plan SHA↔count 绑定（non-waivable），未注册/篡改 `ProbeGemmOuterF32`
  报 hard `TEMPLATE_SHA_UNKNOWN`。回归 guard 184/184、preflight 65/65、QA 26/26。
- 执行前复验：guard strict 3/3 `PASS (errors=0 warnings=0 waived=12)`（仅登记 ELF 的 2 ISA_CTRL+10 ISA_SYNC waived）；
  preflight `PASS targets=4 plans=3 elfs=1 unwaived_errors=0 unwaived_warnings=0 waived=48`；
  `tools/xmnpu_p2_gemm_probe_device.py --check` → `LOCAL PREFLIGHT PASS (sha/structure/sim/plan/guard strict/preflight)`
  （日志 `artifacts/xmnpu/p2gemm/evidence/check_pass_pre_window.log`）。

## 4. guard/preflight 契约草案（给 kc-guard2 登记用）
模块 `xmnpu_p2_gemm_probe.GEMM_PROBE_CONTRACT` 已内含契约（含 `sha256` 表：elf/input/plan_by_count/expected_by_count
与 `count_binding` 说明）；要点：
- **exact-SHA allowlist**：新 ELF SHA `9b1b771b...`（kernel `ProbeGemmOuterF32`，96 words/2560B）；3 个 plan SHA
  `463ccf1e...`/`7749646a...`/`29fbb9ae...`（分别绑定 count=1/2/3）；不得放宽 count 或允许改写后运行；
- **ELF 结构契约**（逐字 96 words，任何偏差 fail-closed）：
  - words[0:8] == UNARY_PROLOGUE_WORDS；word8 == 0xD02FAF1300006004；words[9:34] == A_SETUP_WORDS；
    word34 == D4C06_WORD；
  - words[35:45] == 精确 init 10 words；words[45:56] == 精确 loop 11 words（含 a00 T=4 reg=2 / a00 T=5 reg=3 /
    sync low=0x7000 / f32 MUL `602/00` / f32 ADD `602/01` / 两个 int add `602/14` / s12,s13=7 / d02/13 0xC004 /
    d4c/02 回跳 45）；
  - words[56:61] == [a20 T=8 reg=1, sync low=0x7000, sync7, sync3, D4C06_WORD]；words[61:85] == C_SETUP_WORDS；
    word85 == EXIT；words[86:96] 全 NOP；
  - 禁止：任何 d44/d54 early-exit、sync(0x01,0,0,1)、v1 式 sync low=0 b5l=4、额外 a00/a20/marker。
- **plan 契约**：正好 1 node、2 buffers（`inp 8192 zero`、`out 2048 zero`）、3 args 按上；
  `block=512 dispatch=1 traversal=0 shared=0x20000`；count 只能 1/2/3 且对应各自精确 plan SHA。
- **负例**：`tools/test_xmnpu_p2_gemm_probe.py::test_structure_negatives` 25 项 + count 0/4 拒收，均已本地通过；
  请 guard 契约覆盖同等拒绝测试。
- 契约/复核完成后请回复，我即本地 `--check` 复验并报 lead 申请窗口。

## 5. 真机单次窗口（已执行：仅 count=1，FAIL）
- 脚本：`tools/xmnpu_p2_gemm_probe_device.py`；默认 `--check` 本地门；`--dry-run` 打印脚本；`--run --confirm-window` 才碰 adb。
- 设备目录：`/data/local/tmp/fsr4_npu/xmnpu/p2gemm`（与 v1/v2/v3 分离）；锁 `/data/local/tmp/fsr4_npu/.devlock`；
  运行前健康检查（boot_id 期望 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、root、uptime）；
  run 脚本：`exec 0< .devlock; flock -x 0; cd DEV_DIR; LD_LIBRARY_PATH=...; timeout 30 ../xmnpu_kgraph_run --plan ... --elf-dir . --in-file inp:... --out-file out:out_countK.bin`。
- 推送：1 ELF + 3 plan + input + 3 run 脚本（共 8 文件）；顺序 count=1 → 2 → 3；每个后健康检查并 pull 输出与
  expected 逐字节比较；任一失败/超时/健康异常**立即停止并归档**（不重试）。
- 证据：`artifacts/xmnpu/p2gemm/evidence/{result.json,out_countK.bin,run_countK.sh,countK_runner.txt}`；
  运行临时目录 `/tmp/kc_elem_p2gemm_device`。
- 成功后更新本文件 §结果、`notes/xmnpu-p2-reduce-gemm-design.md`（P-G1 结论）与 `notes/xmnpu-toolchain-status.md`，
  并汇报 lead/kc-ir；若时间允许按 task-103 推进 gemm_v1 最小 K=2/4 原型。
- **实际执行（lead m13995 仅批准 count=1；count2/3 不跑）**：2026-12-23 08:14:15 起，
  `--run --confirm-window`（未改脚本；以 `D.COUNTS=(1,)` 调用 `D.main()` 仅跑 count=1），08:14:20 失败结束：
  - `midaModuleLoadData -> 0`、`midaModuleGetFunction(...ProbeGemmOuterF32) -> 0`、node 执行配置
    `args=3 dispatch=1,1,1 block=512,1,1 shared=131072`、`midaGraphInstantiate -> 0 (0.257 ms)`；
  - `LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 (3806.604 ms)`、`graph-launch nodes=1 iters=1 avg=3806.604 ms FAILED`、
    `graph run failed rc=8`、`RUNNER_RC=8`；无 out 文件生成/未比较。
  - 前后健康：boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变；uptime `447829.41 → 447833.72` 单调；
    `su -c id` 前后均 `uid=0(root) ... context=u:r:ksu:s0`。
  - 证据（`artifacts/xmnpu/p2gemm/evidence/`）：`result.json` sha `db1facb772b838b920479b564203cfdb997f0dbbcac06ace57f740bf7f34e1e5`；
    `count1_runner.txt` `04a2ceb3…`、`run_count1.sh` `06fca04b…`、`failure_summary.txt` `27c8f1a5…`、
    `check_pass_pre_window.log`；既有 `out_count1.bin` 不存在。
  - 遵 lead/guard2 要求：失败即停、未重试、未跑 count2/3、未触设备做任何其它操作；已报 lead 并请 kc-guard2
    冻结实际 ELF `9b1b771b…` + count1 plan `463ccf1e…`（建议共享同一 ELF 的 count2/3 plan 一并冻结）。

## 6. 风险/待验证点（若 FAIL 重点区分）
1. v3a 骨架本身尚未真机（stock unary prologue + count@slot4 loop）；若 count=1 即 FAIL，先区分骨架/广播/TMA 设置。
2. 两个 `a00` 后仅一个 `sync low=0x7000`（stock unary 连续 8 个 a00 后一个 sync；v3a 单 a00 后 sync）——若 FAIL 可考察
   是否需要对每个 a00 间隔/对齐；但按 stock 先例应可。
3. `a00` 的 T（偏移 vreg）与目的 reg 不同的组合：v1 内核有 T=8 reg=任意（已验证点式路径）；本探针 T=4 reg=2 / T=5 reg=3。
4. 广播语义（uniform 偏移被所有 lane 读取）；若输出是 lane0 有效/其余错位，则说明 a00 gather 不会是广播，需要换
   rowparam/其他广播方式（替代方案：每 lane 的 A 值用 TMA 预载成整行或用 `a00` 行 0 的偏移 v5=0/4/8 逐 lane 同地址）。
5. a20 在循环外一次 + sync7/sync3 + C setup；stock unary 是循环体每行 a20+sync；若 FAIL 可区分 store/c 设置路径。
6. **实测（count=1）**：`StreamSync=10` 且耗时 3806.604 ms（v3a 为 `StreamSync=14`/12.070 ms）。两者错误码/时长不同，
   但都是 `LaunchGraphAsync=0` 后 stream sync 返回非 0、无输出；不能归因于 count 循环本身（count=1 时回边仅执行一次退出），
   也不能排除共享 stock-unary prologue / A_SETUP / TMA 描述符 / d4c/06 marker / C_SETUP / 寄存器声明或 sync 形态。
   `notes/xmnpu-isa-tile-smem.md` 记 a00/a20 low16 改 0x2000 → StreamSync=14（~2.2ms）；`notes/xmnpu-asm.md`
   记 vreg 声明过小访问 v2 → StreamSync=14；`notes/xmnpu-isa-quant.md:44` 记 `movi_s(10,255)` → StreamSync=10 且
   5805ms 挂死（copyKernel 哨兵 s10 不能写）。本探针未用 s10 哨兵；3806ms 长耗时提示 kernel 内部等待/超时而非瞬时非法
   参数（StreamSync=14 多为 ~2ms 非法操作）。离线分析优先检查：TMA 描述符/窗口设置（A 满载 4 行 2048B box 的 P1/P2/P3）、
   sync low=0x7000 b4=1 的合法性、循环内多条 a00 与 ALU 指令的依赖、sreg/vreg ABI、d4c/06 marker 是否要求特定返回码、
   C_SETUP/f10 的 store 描述符是否与 out TMA 参数一致。**未复跑/未转 static；后续任何新 ELF 需先 guard 登记与新批准。**

## 7. 复现命令
```
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_probe.py --emit
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_probe.py         # 119/119 PASS
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_probe_device.py --dry-run
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_probe_device.py --check   # guard 入册后应 PASS
# 之后（仅 lead 放行后）：tools/mlvenv/bin/python tools/xmnpu_p2_gemm_probe_device.py --run --confirm-window
```

## 8. 真机单次结果（2026-12-23 08:14，count=1 FAIL）与离线分析线索
- 执行参数：lead 批准仅 count=1；未改脚本文件（`D.COUNTS=(1,)` + `D.main()` `--run --confirm-window`），
  DEV_DIR `/data/local/tmp/fsr4_npu/xmnpu/p2gemm`，`.devlock` flock，timeout 30；实际 ELF/plan SHA 见 §3.1。
- 输出摘要：`midaGraphInstantiate -> 0 (0.257ms)`；`LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 (3806.604ms)`；
  `graph-launch nodes=1 iters=1 avg=3806.604ms FAILED`；`graph run failed rc=8`；`RUNNER_RC=8`；无输出/无 match。
- 健康：前后 boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变，uptime 单调 `447829.41→447833.72`，uid=0 root 前后均在。
  失败即停；未重试；count2/3 未执行；无其它设备操作。
- 证据路径与 SHA（`artifacts/xmnpu/p2gemm/evidence/`）：
  `result.json` `db1facb772b838b920479b564203cfdb997f0dbbcac06ace57f740bf7f34e1e5`；
  `count1_runner.txt` `04a2ceb36770b5d49faa81d1788578ec459cf4e9a58a38c0fd8ce9d09d23cac1`；
  `run_count1.sh` `06fca04b79abb724ca1c2cd7c267d98e6924f98730a1ad9cc62f87071040167a`；
  `failure_summary.txt` `27c8f1a5e38335faa90e02d21c5a457a9a1c3bd25a62f728b44030eb51f4f32a`；
  `check_pass_pre_window.log`。
- 失败后动作：消息 lead（08:21）+ kc-guard2（08:21）请求冻结实际 ELF `9b1b771b…` 与 count1 plan `463ccf1e…`
  （并建议同一 ELF 的 count2/3 plan 一并冻结到 `DEVICE_FAILED_*`，移出 REVIEWED/TEMPLATE，fail-closed）；
  不再运行本 ELF/plan；不做任何未批准的真机操作；不在未登记前生成/运行新 ELF。
- 离线线索排序：
  1) 共享骨架缺陷（v3a FAIL 同源区域）：stock unary prologue(0..7)/count read(d02/13 @word8)/A_SETUP(9..33)/
     `d4c/06` marker(34)/C_SETUP(61..84+`f10`@82)/EXIT(suffix)——任一处非法都可能 StreamSync≠0；
  2) 与 v3a 的差异（StreamSync 10 vs 14、耗时 3.8s vs 12ms）：本探针 A 的 TMA P1/P2/P3 为 512×4 行（box 4 行），
     v3a 单行；box multi-row 在 stock unary 有支持（P3 height=count）但真机未单独验证；也可能是 A_SETUP/C_SETUP
     对 P2 的第 3 维/stride 约定或 4-row box 的额外约束；
  3) 循环内两条 a00（T=4 reg=2、T=5 reg=3）+ 单 sync low=0x7000：v1 内核每 load 后 sync(0x01,0,0,4)，stock unary
     8×a00 后单 sync(0x01,0x7000,0,4)；本探针按 stock，但两条不同 T/目的寄存器组合未真机验证；
  4) d4c/06 marker / C_SETUP / 寄存器声明对齐（sreg/vreg/info）或 `movi_s(10,255)` 禁忌——需离线静态检查；
  5) count=1 仅执行一次循环即退出，回边路径只走一次；但回跳目标/偏移若错仍会执行错位，需核对 d4c/02 目标 45（-10）。
- **结论**：P-G1 单探针未证成；该 ELF/plan 冻结不复用。下一步只离线设计**无回边静态展开对照**与替代路径，不触设备，
  新 ELF/plan 先经 kc-guard2 登记 + lead 批准窗口。

## 9. 无回边静态展开对照方案（离线设计，未生成/未运行）
目标：把“共享骨架/无回边”与“计数循环”解耦，最小化变量，对照 v3a/P-G1 的 FAIL。
- 方案 S1（最小静态展开，K=1，无 d02/13/d4c/02）：保留 stock unary prologue/count read/A_SETUP 与 C_SETUP/marker/EXIT，
  但删除 `d02/13` 回边更新与 `d4c/02` 回跳，只线性执行 K 次外积（K=1 时 = 单次 a00×2+sync+mul+add+a20+TMA store）；
  其余寄存器/同步形态逐字沿用已入册 ELF（唯一差异是回边/计数措辞与长度）→ 用于判断 FAIL 是否来自计数循环本身。
  若 S1 PASS：说明共享 unary 骨架 + A/C TMA 设置可用，问题在回边/循环计数/登记；若 FAIL：确认共享骨架/box/sync 有缺陷。
- 方案 S2（K=2/4 静态展开）：用 K 组固定偏移（vreg 常数偏移或 4i+const），无回边/无动态计数；输出 2/4 行；
  用于直接验证多层外积累加语义与性能；生成新 ELF/plan SHA，必须先 guard2 登记。
- 方案 S3（替代 A 广播/TMA 参数）：若 S1 FAIL 且怀疑 A_SETUP/多行 box，则退化为 stock 已验证的 copyKernel 1×1
  TMA + `pre_store`/ALU：用静态行偏移（每行一个 a00）而非两 desc 循环；或 A 改用 rowparam/`param` 通道（row_fallback 已验证
  rowparam 真机 PASS，8/16/24B 对齐用例），B 以 1×1 conv stock 路径混合。
- 静态展开的 guard 要求：新 ELF（不同 SHA）与 plan 需 kc-guard2 精确结构契约（无回边/无完成计数 d02/13；禁止 d44/d54；
  允许 stock unary prefix/A_SETUP/C_SETUP 与 marker），plan 绑定 count 固定 u64；任何 FAIL 立即归档并冻结，不重试。

## 10. gemm_v1 替代路径（若 P-G1 证伪）
- 路径 A：**静态展开 + stock 已验证算子混合**：K 维小（K=2/4/8）时编译期展开外积；A 广播用 rowparam/单行载入已真机
  验证的 row_fallback（W×R 视图/行别名）或 `tile_pointwise` v1（v1 宽行 16B 对齐要求已记）；B 用 stock TMA 1×1 载入；
  累加用静态展开的 `tile_pointwise` v1；输出走 stock 1×1 conv 或 row_fallback pointwise（避免多行 TMA box/C_SETUP 风险）。
  代价：指令/ELF 大小随 K×C 线性增长，仅适合小 K；K 大时按 K-tile 循环在 host/图级串联多个已登记静态节点（GC 分块）。
- 路径 B：**row_fallback 引擎扩展**：复用已验证的 `_row_fallback_requested`/行别名/`tma_loop_v1` 的行参数通道；
  每 K 行一块，用小 ELF（W≤512、rows≤7）由 GC 生成多节点；不依赖 TMA-in-loop 回边；性能为多节点 launch 开销。
- 路径 C：**stock 1×1 Conv + 逐点 v1 混合**：把 K 维外积当 1×1 深度卷积/矩阵乘分块（stock conv 算子已知真机 PASS），
  累加/激活/量化用已验证 v1 pointwise / stock quant；图编译器生成阶段只拼已登记内核，无新 ISA 模板风险。
- 路径 D：等 kc-asm 定位 TMA-in-loop/stock unary 共享骨架根因后再恢复动态计数 gemm_v1；在此之前不以未验证回边内核
  进入默认 lowering/GC 路径。推荐：先执行 S1 对照（新 ELF/guard 登记+新窗口批准）判定骨架可用性；若 S1 FAIL 则转路径 A/C。
