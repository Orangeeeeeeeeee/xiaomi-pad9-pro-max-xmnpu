# xmnpu P-L2a loop8-safe（tree-70156cb2084c0fe4）：有界计数循环审查与静态链替代方案（纯离线）

> 日期：2026-12-23；代理：kc-asm；模板：`tma_loop_v5_chain_static_f32`
> 状态：**OFFLINE ONLY，未上真机，未注册 guard，未修改 `tools/xmnpu_guard.py` / v4 / loop8**。
> 前置：v5 `static8` 已由 lead 在窗口 2 真机 PASS（evidence `evidence_20261223_132237`），
> `loop8`（ELF `940297cf…` / plan `ce79ab0e…`）仍为 offline-only。

## 1. 设计结论（fail-closed）

1. **拒绝设备计数循环（REJECT_DEVICE_COUNTED_LOOP）**：现有 loop8 不能作为安全设备候选。
   离线审查（`counted_loop_audit.json`）确认：
   - `count` 在运行时从 plan 参数读取（`arg=u64:<count>`），ELF word 8 读槽位 4 的 u64；
     ELF 内**没有**上界检查（`NO_UPPER_BOUND_IN_ELF`）。`count>8` 会越界覆盖 8 行 TMA 窗口/相邻缓冲。
   - **没有零次跳过保护**（`NO_ZERO_TRIP_GUARD`）：从函数入口到 `loop_start=43` 之前没有任何条件分支
     （`conditional_branches_before_loop=[]`）；`count=0` 时行为不可证明（可能错误进入循环或死循环）。
   - `loop8` 回边 word 54 `D4CFAF02000FFFF5`（`d4c/02`，disp=-11 → target 43），计数更新在 word 53，
     循环体含未完整语义化的 `d02/13` 计数模板/`d00` family TMA 循环骨架；stock TMA-in-loop 样本
     （SoftmaxFP16 等）同样依赖未解码 `d00`，且 loop 内 `sync4 + sync7 + sync3` 组合未经真机验证
     （`UNVERIFIED_LOOP_SCAFFOLD`、`UNVERIFIED_IN_LOOP_TMA_SYNC_AND_ADVANCE`、
     `NO_REGISTERED_TMA_LOOP_TEMPLATE`）。
   - 现 guard 仅有 `counted_loop_v1`（copy/fill 精确骨架）与 `tma_pointwise_v1`（无循环）；
     无已注册 `tma_loop` 模板可接纳 loop8。
2. **替代路线（已交付，离线可复现）**：`STATIC_CHAIN_N1_8` —— 复用已真机 PASS 的 exact static8 144 words
   （8 行 TMA、8×f32 `+1.0f`），新 ELF 仅改名 kernel/module 生成新 SHA；用**静态图内 N 个依赖节点**
   （N∈{1..8} 编译期参数）实现 `y = x + N`（逐节点 float32 舍入，等价串行 N 次 `+1.0f`）：
   - 无运行时计数、无 ELF 内循环/回边、无 `d00`/`d02`/`d4c` 新指令；
   - `count=0` 由生成器/plan 校验器/ guard 契约显式拒绝（“host identity/CPU path，不派发 NPU 节点”）；
   - `count>8` 同理由校验器拒绝；运行时循环次数上界 = 8 在 plan 静态可见（节点数 N）。
   - 代价：N 为编译期常量（每个 N 一份 plan），不是单 ELF 运行时循环；要在设备上实现可变 N，
     只能由 host/图调度层按 N 选择对应 plan，或走 lead 审批的多节点图调度。

## 2. 产物与 SHA-256

目录：`artifacts/xmnpu/p2tmaloop_v5safe/`

- 新 ELF：`probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf`
  - sha256 `34c7a8f92a7722c3a7ea77ae100575cf5ffd2c319c4bc4f692aff0b57756c0f8`（2664 B）
  - kernel `ProbeTmaLoopV5ChainF32`，module `probe_p2_tmaloop_v5_chain.mida`，144 words / 1152 B text
  - `k_arg=0003020304020502`，`k_abi=1c0b00012026000018000000`，`k_info=000000000000000007000000`
  - dsmem 131072 B（`llvm.xmnpu.kernel.ProbeTmaLoopV5ChainF32.dsmem` .bss）
  - 144 words **逐词等于 v5 static8**（0 词差异），因此相对 stock unaryABSFloat 的差异同 static8；
    仅 kernel/module 符号名与 ELF SHA 变化（新 ELF 字节不同于 static8 的 `61bfad37…`）。
- plans（8 份，`sha256` 见 index/下表）：`pl2a_v5safe_chain1.xkg` … `pl2a_v5safe_chain8.xkg`
  - 结构：`buf b0..bN 16384 zero`；`node n0..n{N-1}` 同一 ELF，节点 i 使用
    `arg=tma:b{i}:3:0:512,8,1:512,8,1,1:512,8,1,1`（输入）与
    `arg=tma:b{i+1}:3:1:512,8,1:512,8,1,1:512,8,1,1`（输出）各 8 行，`arg=u32:0 arg=u32:0`
    （无 count/u64 参数），`deps=n{i-1}`（i>0），`block=512 dispatch=1 traversal=0 shared=0x20000`。
- 输入/期望文件：`chain1..8.input.bin` / `chain1..8.expected.bin`（各 16384 B = 8×512 float32 LE）。
  - input：固定种子生成伪随机 float32，并在每份输入中嵌入大数（如 2^24 附近）以检验逐节点舍入
    （`16777220 + 1.0f -> 16777220` 的 tie-to-even 行为，不能简化为 `x+N`）。
  - expected：独立 numpy 参考（`np.float32` 逐节点 `y = (y + np.float32(1.0)).astype(np.float32)`，
    重复 N 次；同时 `interpret_chain` 离线解释同一 ELF 语义，逐字节相等）。
- 对照/审计/登记产物：
  - `stock_diff.json`（144 行逐词数据，`stock_unary_sha256`、`static8_elf_sha256`）
  - `word_diff.md`（144 行可读 Markdown 表：idx / stock unaryABSFloat / v5 static8 / v5safe chain）
  - `counted_loop_audit.json`（loop8 拒绝结论、stock TMA loop 4 个样本的 d00 证据、5 条 findings）
  - `guard_manifest.json`（guard 登记请求，`status=REVIEW_REQUESTED_NOT_REGISTERED`）
  - `index.json`（全产物/各链 SHA、风险清单、guard 契约）

| 产物 | SHA-256 |
|---|---|
| ELF `probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf` | `34c7a8f92a7722c3a7ea77ae100575cf5ffd2c319c4bc4f692aff0b57756c0f8` |
| `pl2a_v5safe_chain1.xkg` | `258069f47d6acd71a333565a0704cdc456e028fed8bf2416e64d61470aa25e4d` |
| `pl2a_v5safe_chain2.xkg` | `d93ea5d1070cd4e98b3d0c9625d0490d37e155f6f56e83d34ba6842b74553454` |
| `pl2a_v5safe_chain3.xkg` | `fe9c24337f26e9dab325ba554a87f686b82e9bacb137c1571c5fe581b12600a8` |
| `pl2a_v5safe_chain4.xkg` | `7ac92710ec6936612c3a7742c550f6fb48e2057cfae82a085893100a828d9610` |
| `pl2a_v5safe_chain5.xkg` | `0ff789b53a82a3a3c3ef51ec1cce17d1309bdf4da5db3a46df8b60ecbb0afd46` |
| `pl2a_v5safe_chain6.xkg` | `59f44c66fa0b7fae70a511316be643227d38bc1d9d8da395964c268a02790320` |
| `pl2a_v5safe_chain7.xkg` | `40b4f9b4637316bfff68d3a28822cf7ab748809483600f04cca7e2c5d4eda5e0` |
| `pl2a_v5safe_chain8.xkg` | `1155d3ab0c205ce84f30a3d958cc592aed7a55773dc230a6c0a10abba1b8c27a` |
| `chain1.input.bin` | `77a270f6900e8d09f34ba5c428a062276a26f4f651085203e886169656c5dc71` |
| `chain1.expected.bin` | `9a406d1698726507b5140cb2b40509c3ae1838a3bc11e2ea5a524e7caf0c4d5c` |
| `chain2.input.bin` | `0f4a593b0a44cd0f052a16adf63d9af822c38fb33c406502452f456f1756e816` |
| `chain2.expected.bin` | `a1faee8d45c7c417914c11c4b6069ebd76032cdd9636417cfc8c0b7dd207556c` |
| `chain3.input.bin` | `ed5cba3b7baacbed9478a2844bbf475fbf65c96171302a66c89ba6a3a61d1e83` |
| `chain3.expected.bin` | `141ca349d710d39826fc7e69f4105ae2523e0a45029e9cde994adb7514ce1703` |
| `chain4.input.bin` | `1252f67a1cc05c355a6adcd2f7c19193082584f0dacad6858bbebaeab4347fea` |
| `chain4.expected.bin` | `b1b547ee3623530eab3f7737e8f80785a88b7974478f1fe201cabfc292e91d56` |
| `chain5.input.bin` | `9f8daf2aa43581e98085fc0fe49ac506fe99d7503f231f18b9ac87129055b7f8` |
| `chain5.expected.bin` | `a25ddfdf6ccdeb59e7ad9a6e0e970f684a628bcdcd146721b86af66c085b24f6` |
| `chain6.input.bin` | `9cd5c7fdfd59929cdaf6354f7462572ae522b383580cb47a9c37d7e6f032af77` |
| `chain6.expected.bin` | `0f1b201216165fe3a7e5878b265fa0bf683e8c9a4735f6170bfed3071ef22307` |
| `chain7.input.bin` | `0347feea53a46b2beb8aac01bb2b7bb6129c4a23c7cb0e77d9a3fccd14533b93` |
| `chain7.expected.bin` | `c6dec91db92604cf05d1ea6c316ae76cc248655e6b346358e52435ab5ff09453` |
| `chain8.input.bin` | `78fab0324b6f3a3788b9c787af5fdf98dbf0020a50aaeea1793e547ef3f306b8` |
| `chain8.expected.bin` | `8054f25ac66b172610558e99447108e96941556d078e185634a101b19640a797` |
| `index.json` | `922aa2db4f6acc926216bee05d8554de0e2124d771a1f24171d4ac6a954f11a4` |
| `counted_loop_audit.json` | `53fefec35c52fb27ce4326527a7fb6788cdfc286159f5a4401757532ae90ec1c` |
| `guard_manifest.json` | `4343f04d253ccc7e964a8cb95b26428c60903ea3880c26cfacbbc1cd63cfba25` |
| `stock_diff.json` | `c7758dde9f7a53b56afeaa9678c748b4c250ff31b319377fc2715e3817f30926` |
| `word_diff.md` | `44e3aa8089eaf95da5f228d3612267499f63eb36972a2d5423c329a5b4e4ad2d` |

参考：v5 static8 已真机 PASS 的 ELF sha256 `61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde`
（evidence `evidence_20261223_132237`）；v5 loop8 离线-only ELF `940297cf…`、plan `ce79ab0e…`
（本方案**未**注册、**未**执行 loop8，manifest 显式列入 forbidden）。

## 3. 逐词对照（stock unaryABSFloat vs static8 vs chain）

完整 144 行表见 `word_diff.md` / 机器可读 `stock_diff.json`。结论：

- **chain ≡ static8**：144/144 words 完全一致（`all_144_words_identical_to_static8=true`）。
- **vs stock unaryABSFloat（同索引比较）**：47/144 相同，97/144 不同（`word_diff.md` 每行给出
  `differs_stock_same_index`）。差异来源仅为已验证的 static8 变换：
  1. words[0:35] 与 stock 完全相同（prologue / 参数 / 描述符 setup 等）；
  2. word 35 插入 `movi_v v10, 1.0f` = `7020AF023F800000`（stock 无此行，后续 stock words 右移 1 位）；
  3. 新 words[36:144] 对应 stock words[35:143]（新 index j ↔ stock j-1）；其中 stock 的 8 个
     `ABS` 指令（stock index 62,67,72,77,82,87,92,97）被替换为 `602/01` f32 ADD
     （mode=1, src_a 为原 ABS 的 vreg, src_b=v10），对应新 index 63,68,73,78,83,88,93,98；
     其余对应 TMA/sync/描述符/cleanup 词逐位保留；
  4. 因整体右移 1 位，stock words[143] 被丢弃；新 word 143 对应 stock word 142（末尾 NOP 组），
     仍为 NOP。尾部连续 NOP 与部分同索引仍为 NOP 的词解释了 47 个同索引相同词的一部分。
- **与 stock 真 TMA-in-loop 二进制（elf17 concat、elf50 rotate90、SoftmaxFP16/FP32）对照**：
  - stock 循环均依赖 `d00` family（`d00/06/13/14/15/1b` 等）做循环计数/索引，回边/守卫用
    `d4c/02`/`d44/02` + `d02/13` 模板；本方案**没有**新增这些指令（ELF 中仅保留 static8 继承的
    word 8 / 106 `d44` 分支词，字节与真机 PASS 的 static8 一致）。
  - 本方案以“图节点链”替代 ELF 内循环：TMA A/C 8 行静态描述符与 `sync4/sync7/sync3` 配方与
    static8 完全一致；节点间通过 `deps` 串行化，N 由 plan 节点数静态确定。
- 对照表原始库存样本路径：`artifacts/mac-analysis/kernels/elf17_concatFloat_TMA_block_0.elf`、
  `elf50_rotate90KernelFloat.elf`、`elf51_SoftmaxFP16.elf`、`elf56_unaryABSFloat.elf`；
  loop8 逐词审查数据在 `counted_loop_audit.json`（loop8 words=96、count_read=[8]、
  count_update=[53]、loop_start=43、回边 index 54 disp=-11 target 43、无循环前条件分支）。

## 4. 负例 / 静态校验覆盖

- count 校验（`_validate_count` / `gen_plan` / `reference_chain`）：拒绝 `0`（提示 host identity/CPU path，
  不得派发 NPU 节点）、`-1`、`9`、`16`、`True/False`、`1.0`、`"1"`、`None`；接受 1..8。
- plan 变异拒绝：错误几何（rows=4）、缺/错 `deps`、丢 buffer、buffer 大小/初始化错误、新增
  `arg=u64:8`、新增 edge/subbuf/额外 node、改 kernel/ELF/block/dispatch/shared、未知 key、缺 node、空 plan、
  N 不匹配（期望 N=3 给 N=2）——`check_plan` 全部报错。
- ELF：新 ELF 结构/元数据/k_arg/k_abi/k_info/dsmem 校验；`check_chain_elf` 拒绝 static8 ELF（kernel 名不符）、
  截断 ELF、空字节、内核 text 词字节翻转；`interpret_chain` 对 1..8 与独立 numpy expected 逐字节一致。
- 离线卫生：生成器 AST 检查无 `subprocess/socket/paramiko/requests/urllib/http` 等导入、无
  `os.system/popen/exec*`、源码无 `adb / push / ssh / http` 字符串；测试不触设备/网络。
- 可复现性：`emit_all` 两次独立生成与磁盘产物逐字节一致；CLI `--stock-check`、`--check`、`--audit` 全部通过。

## 5. Guard 登记请求（供 lead，不改 `xmnpu_guard.py`）

- 登记文件：`artifacts/xmnpu/p2tmaloop_v5safe/guard_manifest.json`（生成时为 `status=REVIEW_REQUESTED_NOT_REGISTERED`，
  `device_verified=false`、`device_allowed=false`；manifest 保持审查时 SHA `4343f04d…`）。
  **后续**：lead/guard 已按独立审查（`notes/xmnpu-guard-review-v5safe.md`、guard §9.52）登记 ELF `34c7a8f9…`
  与 8 个 plan；当前 `tools/xmnpu_guard.py elf/plan` strict 实测均 PASS（waived=18 policy findings，errors=0）。
- 建议模板名：`tma_loop_v5_chain_static_f32`；契约要点：
  - pin 精确 ELF sha256 `34c7a8f92a7722c3a7ea77ae100575cf5ffd2c319c4bc4f692aff0b57756c0f8`、
    kernel `ProbeTmaLoopV5ChainF32`、144 words/1152 B；pin 各 N plan sha（见上表）；
  - 允许 count（节点数）N∈[1,8]；禁止 count=0 的 NPU 节点（host identity）、禁止 N>8、禁止任何
    ELF 内计数循环/未注册 loop8（`940297cf…` / `ce79ab0e…`）；
  - 仅允许 8 行 TMA 几何 `512,8,1:512,8,1,1:512,8,1,1`、每节点 2 个 TMA 描述符
    （fmt=3, gid=0/1）+ 2 个 `u32:0` 参数、`deps` 链、`block=512 dispatch=1 traversal=0 shared=0x20000`、
    每缓冲 16384 B zero 初始化；禁止 subbuf/别名/in-place（out buffer == in buffer）；
  - 负例见 manifest 的 `negative_cases`（§4）；单窗建议见 §7。
- 元数据修正（已做）：`index.json` `chains[N].node_args` 原先只列每节点第一条 TMA arg；现改为每节点完整 4 条
  args 的嵌套列表，并保留 `node_args_first`/`node_args_flat` 兼容字段；生成器 `check_artifacts` 与测试已加自检。
  本次仅改 `index.json` 元数据，ELF/plan/input/expected/`guard_manifest.json` 的 SHA 未变；新 index SHA 见 §2。
- 本代理未改动 guard/未自行注册；登记由 lead/guard 完成。

## 6. 测试与复现命令

统一：`tools/mlvenv/bin/python`；cwd 为仓库根。

```bash
# 新方案本地测试（1230 passed, 0 failed；evidence/ 运行时目录不计入 pinned 产物集合）
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5safe.py

# 单窗设备脚本纯本地/mock 测试（40 tests OK；不触设备；覆盖 chain1..8）
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5safe_device.py

# chain1..8 host-only preflight（不触 adb/设备；PASS 打印 pin/guard/runner 命令）
for n in 1 2 3 4 5 6 7 8; do
  tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe_device.py --check --variant chain$n
done

# 定向产物审计/重建（不触设备）
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe.py --stock-check
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe.py --check
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe.py --audit
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe.py --emit

# 回归（实际运行结果）
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5.py            # 278 passed
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5_device.py     # 27 tests OK
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v4.py            # 174 passed
tools/mlvenv/bin/python tools/test_xmnpu_guard.py                    # ran=184 failures=0 PASS
```

（本任务未运行 device `--run`，未执行 adb/push/ssh 或任何真机操作。）

## 7. 单窗设备脚本与窗口命令（chain1/chain2 已 PASS；chain3..8 脚本已备，待 lead 逐窗批准）

- 脚本：`tools/xmnpu_p2_tmaloop_v5safe_device.py`，支持 `--variant chain1`..`chain8`
  （loop8 / static8 / chain0 / chain9 等其它名字一律 rc=4，且在任何 adb 调用前拒绝）。所有变体共用同一
  144-word ELF `34c7a8f9…`；每个变体按 `index.json` 的 plan/input/expected pin 与脚本内嵌批准值逐项比对。
- host-only 自检（不触 adb/设备）：
  - `tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe_device.py --check --variant chainN`（N=1..8 均 PASS）
  - 校验：ELF 144 词/ABI/info/.k_arg、plan 精确文本与结构（chain1=1 node/2 buffer b0,b1；
    chainN=N node/N+1 buffer b0..bN、节点 n0..n{N-1}、`deps=n{i-1}`、每节点 4 args：tma 输入/输出 + 两个 `u32:0`），
    16 KiB CPU 参考（float32 逐节点 `+1.0f`）、无 loop8/无 count/u64、index `node_args` 完整嵌套列表、
    manifest pin、`xmnpu_p2_tmaloop_v5safe.py --check/--audit`、guard strict（默认 waiver，无
    `--lax/--no-waiver`）ELF 与对应 plan 均 PASS、runner pin、脚本 `sh -n`；打印精确 runner 命令。
  - 生成器 `tools/xmnpu_p2_tmaloop_v5safe.py --check` 现允许产物目录仅多出 `evidence/` 子目录
    （单窗证据目录；其他额外文件仍判失败），故 chain1 真机 evidence 落盘后 `--check` 仍 PASS。
- runner：`/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run`，实测 sha256
  `ae37d85af7f25167094d3710db9df04b2908f7554603f44238d6fa18001cf50c`（171072 B；lead 在设备锁下
  于 2026-12-23 15:21 核对，与 v5 static8 PASS 同一二进制）。仓库 `tools/npu/out/xmnpu_kgraph_run`
  是旧构建 `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`，仅作信息记录，
  **不推送、不使用**。脚本运行前读取远端 runner sha256 并必须等于 `ae37d85a…`。
- **chain1 窗口（已执行 PASS，见 §10）**：
  `tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe_device.py --run --confirm-window --variant chain1`
  - 远程目录：`/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5safe/chain1_258069f47d6a_<ts>/`；远端文件名：
    `probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf`、`pl2a_v5safe_chain1_258069f47d6a.xkg`、
    `chain1_77a270f6900e.input.bin`、`b1_9a406d169872.expected.bin`、`run_chain1_258069f47d6a.sh`。
  - runner 命令：`timeout 30 /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run --plan pl2a_v5safe_chain1_258069f47d6a.xkg --elf-dir . --in-file b0:chain1_77a270f6900e.input.bin --out-file b1:b1_9a406d169872.expected.bin`
  - 证据：`artifacts/xmnpu/p2tmaloop_v5safe/evidence/evidence_20261223_152151/`（result.json、runner.txt、
    out.bin、run.sh、health_before/after.json、sha256sums.txt）。
- **chain2 窗口（已执行 PASS，见 §11）**：
  `tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe_device.py --run --confirm-window --variant chain2`
  - pin：plan `d93ea5d1070cd4e98b3d0c9625d0490d37e155f6f56e83d34ba6842b74553454`、
    input `0f4a593b0a44cd0f052a16adf63d9af822c38fb33c406502452f456f1756e816`、
    expected `a1faee8d45c7c417914c11c4b6069ebd76032cdd9636417cfc8c0b7dd207556c`；
    ELF 不变 `34c7a8f9…`。
  - 远程目录：`/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5safe/chain2_d93ea5d1070c_<ts>/`；远端文件名：
    `probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf`、`pl2a_v5safe_chain2_d93ea5d1070c.xkg`、
    `chain2_0f4a593b0a44.input.bin`、`b2_a1faee8d45c7.expected.bin`、`run_chain2_d93ea5d1070c.sh`。
  - runner 命令：`timeout 30 /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run --plan pl2a_v5safe_chain2_d93ea5d1070c.xkg --elf-dir . --in-file b0:chain2_0f4a593b0a44.input.bin --out-file b2:b2_a1faee8d45c7.expected.bin`
  - 同一证据格式 `artifacts/xmnpu/p2tmaloop_v5safe/evidence/evidence_<ts>/`。
- **chainN 窗口（N=3..8，脚本已备、host-only `--check` PASS；须 lead 逐窗审查批准后单独执行）**：
  `tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe_device.py --run --confirm-window --variant chainN`
  - 远程目录：`/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5safe/chainN_<plan12>_<ts>/`；远端文件名：
    `probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf`、`pl2a_v5safe_chainN_<plan12>.xkg`、
    `chainN_<input12>.input.bin`、`bN_<expected12>.expected.bin`、`run_chainN_<plan12>.sh`。
  - runner 命令：`timeout 30 /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run --plan pl2a_v5safe_chainN_<plan12>.xkg --elf-dir . --in-file b0:chainN_<input12>.input.bin --out-file bN:bN_<expected12>.expected.bin`
  - 期望：N node/N+1 buffer b0..bN、`deps=n{i-1}` 链（n0→n1→…→n{N-1}）、每 node 4 args、整段 16384 B 输出
    与 expected 逐字节一致；证据同上，逐窗单独批准/执行，任何 FAIL 即停。
- 单窗安全属性（两变体一致）：脚本自身持 `/data/local/tmp/fsr4_npu/.devlock` flock、单次 runner 调用
  （无重试、无变体切换）、`timeout 30`、运行前后健康检查（boot_id/uptime/uid=0/无残留）、push 仅到
  `/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5safe/` 带 SHA 文件名、拉回完整 16384 B 逐字节比较、异常即停、
  清理 remote 并记录 evidence/`SCRIPT_RESULT`。
- 成功判据：`SCRIPT_RESULT variant=<v> ... ok=true`、`match=True`、拉回 16384 B 与 expected 逐字节一致、
  boot_id 不变、uptime 单调、uid=0、无残留、远端 runner sha=`ae37d85a…`；任何不符立即停并离线分析。
- 后续（另行批准）：chain2 PASS 后，chain3..8 逐窗单独批准/超时/清理，不批量并发；loop8 继续
  offline-only 拒绝，不得因静态链方案而进入设备窗口。

## 8. 风险清单（摘要）

- 本方案新 ELF 自身**尚未真机执行**；其 144 words 与已 device-PASS static8 逐词一致（仅符号名/SHA 变化）。
- 多节点 plan 执行、同 ELF 多节点复用、`shared=0x20000` 多缓冲/DSMEM 分配、节点间依赖串行化：
  N=1（chain1）与 N=2（chain2）已真机 PASS（§10/§11）；N=3..8 只有离线 `--check`/mock 测试，尚未真机验证。
- `expected` 是 float32 逐节点舍入（非 `x+N`）；若未来换累加顺序/融合实现，必须重算并重新比对。
- N 为编译期常量（每 N 独立 plan/登记），非运行时计数循环；不要把它当作 loop8 的运行时替代品。
- 未改 guard：登记由 lead/guard 完成（§9.52），strict 已 PASS；窗口仍须 lead 批准后执行。
- loop8 继续冻结为 offline-only；不得因本方案上线而将 loop8 加入设备窗口。
- 设备脚本 chain1/chain2 `--run` 已由 lead 真机 PASS；chain3..8 `--run` 尚未执行（本任务纯离线）；
  mock 测试仅验证控制流/证据契约，不替代真机窗口。
- `index.json` 元数据已修（新 SHA 见 §2）；独立审查 note `notes/xmnpu-guard-review-v5safe.md` 与
  `tools/xmnpu_guard.py` 中的旧 index SHA 需由 lead/guard 同步（本代理未改这两个文件）。

## 9. Guard 独立审查索引（kc-guard3，2026-12-23 15:00，设备未执行）

- 独立审查报告：`notes/xmnpu-guard-review-v5safe.md`（SHA256 `7b644082bb229c085f9898365c4cd9c3d55f5c2aae4db521d6761ad6bacf0ac0`）。
- 审查结论：v5safe ELF `34c7a8f9…` 与 8 个 `pl2a_v5safe_chainN.xkg` **可登记为 device NOT RUN**；loop8 继续拒绝/保持 offline-only。
  ELF 144 words 与 device-PASS static8 `61bfad37…` 逐词一致；未登记 strict 的 18 个 findings 全为 policy（`d4c/06`×2 + `d60` sync×16），无 hard。
  8 链接的 expected 独立 numpy 复算逐字节一致，输入/输出均 16384 B、8 行全量比较；未发现 OOB/负 offset/未初始化读。
- 登记建议：`REVIEWED_P1_ELF_SHA256` 加 `34c7a8f92a7722c3a7ea77ae100575cf5ffd2c319c4bc4f692aff0b57756c0f8`；
  `BASELINE_PLAN_SHA256` 可选加 §2 的 8 个 plan SHA（完整清单见审查报告 §3.1）。**注意**：plan SHA 登记是 waiver，会把嵌入 ELF 的 policy findings 一起豁免（仅登记 plan 时 plan 校验即可 PASS，即使 ELF 未登记）；窗口脚本必须单独校验 ELF/plan/input/expected SHA。
- 窗口建议（由 lead 批准、持锁、单次、timeout 30s、健康检查与清理）：先 chain1（b0/b1），PASS 后再 chain2（b0/b2），之后视情况分阶段 chain3..8；不得批量并发，不得用 loop8。
- 需作者修正的元数据：`index.json` 的 `chains[N].node_args` 只列了每节点第一条 TMA arg（完整 4 条以 plan/`guard_contract` 为准）；**已修正**（完整 4 条嵌套列表 + `node_args_first`/`node_args_flat`，生成器/测试自检；新 index SHA `922aa2db…`，已审 ELF/plan/input/expected/manifest SHA 未变）。审查 note 的旧 SHA 待 lead/guard 同步。
- 已知 guard 缺口（不阻塞本次，建议后续修）：`BASELINE_PLAN_SHA256` 可掩盖嵌入 ELF 的 policy findings；plan 校验不检查 deps 完整性、buffer 几何、shared、in-place 等（独立负例实测 PASS/A/B）；guard 不是 allowlist，policy-clean 变异 ELF 可直接 PASS。故窗口门禁依赖 `--check`、manifest pin 与 16 KB 输出逐字节比对。

## 10. chain1 单窗真机 PASS（2026-12-23 15:21:51，lead）

- 审查/登记：notes/xmnpu-guard-review-v5safe.md（kc-guard3，最终 243 行 + §10 后记）；
  guard §9.52 登记 ELF `34c7a8f9…` 与 chain1..8 plan；新增
  `tools/test_xmnpu_guard_v5safe_registry.py` 6/6。
- 脚本/runner 修正：kc-asm 的 `tools/xmnpu_p2_tmaloop_v5safe_device.py` 初稿 pin 旧仓库
  runner `6cccfb7a…`，lead 15:21 在设备锁下实测远端
  `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` = `ae37d85a…`（171072 B，与 v5 static8
  PASS 窗口同一二进制），已改为 pin `ae37d85a…`、repo 副本仅信息记录；24 mock 测试与
  `--check --variant chain1` PASS。metadata 修正（index.json node_args 全 4 条）新 SHA
  `922aa2db4f6acc926216bee05d8554de0e2124d771a1f24171d4ac6a954f11a4`，已同步 review §10。
- 单窗：`tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe_device.py --run
  --confirm-window --variant chain1`（15:21:51）。remote 目录
  `/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5safe/chain1_258069f47d6a_20261223_152151`。
  结果：runner rc=0、`midaGraphInstantiate` 0、`LaunchGraphAsync=0 StreamSync=0
  DeviceSync=0 (1.171 ms)`、1 node/0 edges/2 bufs（b0/b1）、out 16384 B sha256
  `9a406d1698726507b5140cb2b40509c3ae1838a3bc11e2ea5a524e7caf0c4d5c` 与 expected 逐字节
  一致；health before/after OK（boot_id 26dedf3e… 不变、uptime 473484.93→473485.43、
  uid=0）、cleanup ok、无残留、无重试；远端 runner sha 记录 `ae37d85a…`。
- 证据：`artifacts/xmnpu/p2tmaloop_v5safe/evidence/evidence_20261223_152151/`
  （result.json、runner.txt、out.bin、run.sh、health_before/after.json、sha256sums.txt）。
- 下一步：扩展脚本支持 chain2（2 node/3 buffer b0..b2，plan `d93ea5d1…`、input
  `0f4a593b…`、expected `a1faee8d…`），`--check --variant chain2` PASS 后 lead 批准
  chain2 单窗；PASS 才考虑 chain3..8；loop8 继续拒绝。

## 11. chain2 单窗真机 PASS（2026-12-23 15:30:07，lead）

- kc-asm 扩展 `tools/xmnpu_p2_tmaloop_v5safe_device.py` 支持 chain2（2 node/3 buffer
  b0..b2、plan `d93ea5d1…`、input `0f4a593b…`、expected `a1faee8d…`），并同步 runner pin
  修正说明；`test_xmnpu_p2_tmaloop_v5safe_device.py` 34/34 PASS、`--check --variant chain2`
  PASS（chain3 rc=4 拒绝）。
- 单窗（15:30:07）：`--run --confirm-window --variant chain2`；remote
  `…/p2tmaloop_v5safe/chain2_d93ea5d1070c_20261223_153007`。runner rc=0；plan nodes=2
  edges=0 bufs=3；node n0/n1 同一 ELF/fn、args=4、block=512 shared=0x20000；graph roots(1)
  n0、edges(1) n0->n1；instantiate graph nodes=2；LaunchGraphAsync=0 StreamSync=0
  DeviceSync=0 (1.014 ms)；out 16384 B sha `a1faee8d45c7c417914c11c4b6069ebd76032cdd9636417cfc8c0b7dd207556c`
  == expected；health before/after OK（boot_id 26dedf3e…、uptime 473981.06→473981.59、
  uid=0）、cleanup ok、无残留、无重试。
- 证据：`artifacts/xmnpu/p2tmaloop_v5safe/evidence/evidence_20261223_153007/`。
- 下一步：脚本扩展到 chain3..8（逐窗单次，先 chain4/chain8 或按批准顺序），验证 N>2
  的同一 ELF 多节点复用/shared 预算；任何窗 FAIL 立即停并离线分析，loop8 仍拒绝。

## 12. chain3..8 单窗脚本扩展（2026-12-23，纯离线，未触设备）

- `tools/xmnpu_p2_tmaloop_v5safe_device.py` 扩展 `--variant chain1`..`chain8`：内嵌 index 中
  chain1..8 的 plan/input/expected SHA，逐变体校验 N node/N+1 buffer b0..bN、`deps=n{i-1}`、每节点
  4 args、`bN` 输出 buffer、16 KiB 全量输出；保留 chain1/chain2；loop8/static8/chain0/chain9 等 rc=4
  在 adb 之前拒绝。remote dir 为 `chainN_<plan12>_<ts>`，输出 `bN_<expected12>.expected.bin`。
- `--check --variant chain1`..`chain8` 全部本地 PASS（含 guard strict、CPU 参考、index/manifest pin、
  node_args 自检、runner pin `ae37d85a…`、脚本 `sh -n`）。
- `tools/test_xmnpu_p2_tmaloop_v5safe_device.py` 扩到 40 tests OK（新增 chain3..8 检查、plan/pin/
  node_args 负例、N 节点计划解析、运行成功/证据/输出名、单次无重试等；全部 mock/离线）。
- 未执行任何 adb/push/设备/guard/commit 操作；chain3..8 真机窗口由 lead 逐窗批准。

## 12. chain3..8 单窗真机 PASS（2026-12-23 15:37:45–15:37:55，lead）

脚本 `tools/xmnpu_p2_tmaloop_v5safe_device.py` 扩展 chain1..8（kc-asm，40 mock tests OK；
`--check --variant chainN` 全 PASS；loop8/其它 rc=4）；lead 逐窗 `--run --confirm-window
--variant chainN` 单次执行，任一窗均为 runner rc=0、graph edges=0（依赖以 add-node deps
表达，n0..n{N-1}）、out 16384 B 与 expected 逐字节一致、health before/after OK（boot_id
26dedf3e… 不变、uid=0）、cleanup ok、无残留、无重试：

| N | timestamp | plan nodes/bufs | instantiate | launch/sync | out sha256（== expected） |
|---|---|---|---|---|---|
| 3 | 20261223_153745 | 3 / 4 (b0..b3) | 0.558 ms | 1.070 ms | `141ca349d710d39826fc7e69f4105ae2523e0a45029e9cde994adb7514ce1703` |
| 4 | 20261223_153747 | 4 / 5 | 1.021 ms | 1.638 ms | `b1b547ee3623530eab3f7737e8f80785a88b7974478f1fe201cabfc292e91d56` |
| 5 | 20261223_153749 | 5 / 6 | 0.922 ms | 1.366 ms | `a25ddfdf6ccdeb59e7ad9a6e0e970f684a628bcdcd146721b86af66c085b24f6` |
| 6 | 20261223_153751 | 6 / 7 | 1.093 ms | 1.677 ms | `0f1b201216165fe3a7e5878b265fa0bf683e8c9a4735f6170bfed3071ef22307` |
| 7 | 20261223_153753 | 7 / 8 | 1.160 ms | 1.337 ms | `c6dec91db92604cf05d1ea6c316ae76cc248655e6b346358e52435ab5ff09453` |
| 8 | 20261223_153755 | 8 / 9 | 1.122 ms | 1.333 ms | `8054f25ac66b172610558e99447108e96941556d078e185634a101b19640a797` |

- 全部证据在 `artifacts/xmnpu/p2tmaloop_v5safe/evidence/evidence_<ts>/`（每窗 result.json、
  runner.txt、out.bin、run.sh、health_before/after.json、sha256sums.txt）。
- 结论：同一 ELF 在 N=1..8 依赖链上真机逐位正确；N=8 时 8 节点×shared 0x20000 与 9 buffer
  （144 KiB）由 runner 正常实例化/执行（instantiate ~1.1 ms，launch ~1.3 ms），未出现
  shared/DSMEM 资源问题或崩溃；loop8 保持拒绝/offline-only，**不**把静态链当作运行时计数
  循环替代品。
- chain1/chain2 证据同前（15:21/15:30，见 §10/§11）；`tools/test_xmnpu_p2_tmaloop_v5safe.py` 1230
  PASS（含 evidence 目录排除修正），`test_xmnpu_p2_tmaloop_v5safe_device.py` 40 OK。
