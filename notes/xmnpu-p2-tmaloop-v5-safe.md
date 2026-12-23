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
| `index.json` | `45f717a8465571999cced373f1eaa9659a61e5d98a6fe551e5a9976a05450d05` |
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

- 登记文件：`artifacts/xmnpu/p2tmaloop_v5safe/guard_manifest.json`（`status=REVIEW_REQUESTED_NOT_REGISTERED`，
  `device_verified=false`、`device_allowed=false`，**不是**已注册/已放行）。
- 建议模板名：`tma_loop_v5_chain_static_f32`；契约要点：
  - pin 精确 ELF sha256 `34c7a8f92a7722c3a7ea77ae100575cf5ffd2c319c4bc4f692aff0b57756c0f8`、
    kernel `ProbeTmaLoopV5ChainF32`、144 words/1152 B；pin 各 N plan sha（见上表）；
  - 允许 count（节点数）N∈[1,8]；禁止 count=0 的 NPU 节点（host identity）、禁止 N>8、禁止任何
    ELF 内计数循环/未注册 loop8（`940297cf…` / `ce79ab0e…`）；
  - 仅允许 8 行 TMA 几何 `512,8,1:512,8,1,1:512,8,1,1`、每节点 2 个 TMA 描述符
    （fmt=3, gid=0/1）+ 2 个 `u32:0` 参数、`deps` 链、`block=512 dispatch=1 traversal=0 shared=0x20000`、
    每缓冲 16384 B zero 初始化；禁止 subbuf/别名/in-place（out buffer == in buffer）；
  - 负例见 manifest 的 `negative_cases`（§4）；单窗建议见 §7。
- 若 lead 决定注册：请按既有 `counted_loop_v1`/`tma_pointwise_v1` 风格新增独立模板并补 `test_xmnpu_guard.py`
  正/负例；本代理未改动 guard/未自行注册。

## 6. 测试与复现命令

统一：`tools/mlvenv/bin/python`；cwd 为仓库根。

```bash
# 新方案本地测试（1189 passed, 0 failed）
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5safe.py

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

## 7. 真机单窗建议（仅供 lead，未执行）

- 前提：lead 审阅并注册/批准 `tma_loop_v5_chain_static_f32` 契约；持有设备锁；与 static8 同健康检查
  （boot_id 不变、uid=0、uptime 单调）；单次执行 + 超时。
- 最小顺序：先只跑 `chain1`（同 static8 语义，仅新 ELF/plan 名），确认多节点计划格式被 runner 接受且
  输出 `expected` 逐字节一致；再跑 `chain2`（2 节点、3 缓冲、`deps` 链）验证多节点复用同一 ELF 与
  `shared=0x20000` 分配；通过后再考虑 `chain3`..`chain8`（建议每次单独超时/清理，不批量并发）。
- runner 调用模板（在隔离 remote 目录内，计划/ELF/输入文件已 push；**未执行**）：
  `timeout 30 ../xmnpu_kgraph_run --plan pl2a_v5safe_chain1.xkg --elf-dir . --in-file b0:chain1.input.bin --out-file b1:chain1.expected.bin`
  （chain2 用 `--in-file b0:chain2.input.bin --out-file b2:chain2.expected.bin`；buffer 名为 plan 中 `b0`/`bN`，
  注意不是 static8 的 `a`/`c`）。
- 观察项：runner 是否能对同一 ELF 多次实例化/调度；每个节点 dsmem 0x20000 与共享内存预算；输出 buffer
  内容逐字节等于 `chainN.expected.bin`；若任一异常立即停止并离线分析（不重试）。
- 风险：多节点串行图调度与 `shared=0x20000 × N` 占用未经真机验证；若 runner/设备资源不足，回退
  host 循环逐次 launch static8 节点（每次 `+1.0f`），但需 lead 另行确认与窗口。

## 8. 风险清单（摘要）

- 本方案新 ELF 自身**尚未真机执行**；其 144 words 与已 device-PASS static8 逐词一致（仅符号名/SHA 变化）。
- 多节点 plan 执行、同 ELF 多节点复用、`shared=0x20000` 多缓冲/DSMEM 分配、节点间依赖串行化未经真机验证。
- `expected` 是 float32 逐节点舍入（非 `x+N`）；若未来换累加顺序/融合实现，必须重算并重新比对。
- N 为编译期常量（每 N 独立 plan/登记），非运行时计数循环；不要把它当作 loop8 的运行时替代品。
- 未改 guard：guard 目前不会自动识别新模板，需 lead 按本 note §5 与 manifest 登记后才能派发设备窗口。
- loop8 继续冻结为 offline-only；不得因本方案上线而将 loop8 加入设备窗口。
