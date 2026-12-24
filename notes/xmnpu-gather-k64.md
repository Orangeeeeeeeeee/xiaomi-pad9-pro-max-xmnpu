# P1 Gather K>64 多段化（2026-12-24，Team task-16；主机验证 + 真机单窗）

工作树基点：`e2798d7`（实现前）；前端实现与主机/guard 验证见 §1–§5，随后以
既有 stock ELF 冻结单 case 并完成唯一真机单窗（2026-12-24 12:22，见 §6，独立复核
`notes/xmnpu-guard-review-gather-k64.md`）；未改 guard/ELF/设备路径；提交与 SDK 同步见
仓库历史、toolchain §70 与本轮同步记录。

## 问题

ONNX 前端 `tools/xmnpu_onnx_min.py` 的 Gather（常量一维 indices）原先固定发射一个
stock `gather` 节点。stock gather 的 K（一次 gather 的索引个数）只对 `K <= 64` 验证：
`tools/xmnpu_guard.py` 对 K>64 直接报错（非 waiver），`tools/xmnpu_lowering.py`
也把 K>64 判为不支持；`tools/xmnpu_layout_ops.py` 的 `layout_gather` 自身上限更小
（`_gather` 拒绝 K>32）。因此 ONNX 中 Gather 的常量索引个数 K>64（例如 NLC/HWC 上
对 C、H 轴取较多 token）在进入图编译器后没有合法 lowering。

目标是不改 guard、不新增 ISA/ELF，只用现有已在真机/本地验证的节点契约表达等价图：
stock `gather`（每次 K<=64）+ `layout_transpose`（rank<=5，展开为 copy2d 相邻
swap）+ `layout_channel_concat`（展开为 copy2d 拼行）+ 原有图求值器。

## 设计 / 实现

只修改 `tools/xmnpu_onnx_min.py`（新增 `Frontend._emit_gather_k64`，
Gather 分支加 `K <= 64 ? 原路径 : helper` 分派）；`tools/xmnpu_layout_ops.py`
无需改动。K<=64 路径保持原样（仍是单节点、原字段原样）。

`_emit_gather_k64(out, buf, dims, axis, idxv, dt)` 流程：

1. 检查 `K > 64`、`K <= 65535`、dims 全正。
2. 若物理 gather 轴不是最后一轴：要求 rank<=5，构造 `perm = 非轴维 + [axis]`，
   发射 `layout_transpose(dims, perm, dtype)` 到中间张量；否则无需转置。
   （NHWC 物理轴映射、负 axis 归一化已在原 Gather 分支完成；helper 接收物理 axis。）
3. 将 indices 每 64 个切一段（`chunks`），对每段发射 stock `gather`
   （`dims=转置后形状`、`axis=rank-1`、`K=len(chunk)<=64`、`idx_hex` 为 `<i4`）。
4. 发射 `layout_channel_concat`：`n=1,h=1,w=outer=prod(tdims[:-1])`，
   `cs=src_cs=chunk sizes`，`dst_c=K`，把各段拼成完整 K 维。
5. 若做过第 2 步转置，发射逆 `layout_transpose`（`cdims=转置后形状最后维替换为 K`，
   `inv = perm` 的逆置换）回到原物理维序。

关键的节点契约不变：`layout_transpose`/`layout_channel_concat` 只进入
`xmnpu_layout_ops.expand_ir` 展开为 copy2d（rows 自动按 MAX_ROWS 分段，
`dst_c <= 65535` 受 TMA u16 限制）；stock gather 节点每个都满足 K<=64；
输出 metadata（`dt/n/dims/nhwc/buf`）与原先一致。

数值语义：f16/i8 Gather 是逐元素搬运，无算术，结果需逐位等于 numpy `np.take`
参考。索引合法性（负索引、越界）仍由原 Gather 分支在构造前检查并报出带
节点/索引位置/值的诊断，不落入本 helper。

## 验证

新增 `tools/test_xmnpu_onnx_gather_k64.py`（13 个 case + 1 个诊断 case），
每个 case 走 `OM.parse_model -> OM.Frontend(...).run -> LO.expand_ir ->
GC.compile_graph -> GC.interpret`，与 numpy 参考逐字节比较。覆盖：

- K<=64 回归：f16/i8 rank4（应为单 gather 节点，节点数 1->1）。
- f16/i8、rank-1、rank-4（dims `[2,3,4,5]`）axis 0/1/2/3；含 outer=inner=1
  （`[1,1,1,16]` axis3）、负 axis `-2`、K=65/70/130（2/3 段）、i8/f16 混用。
- NHWC Conv(f16,C=16) -> Gather(C) K=70 与 Gather(H) K=70（后者需
  transpose 往返 + concat）。
- 每个 case 断言：发出/展开后的每个 gather 都有 `1<=K<=64`；K>64 时 gather
  段数 = ceil(K/64) 且含 `layout_channel_concat`；展开后无 `layout_*` 残留；
  解释器输出与 numpy 完全一致。测试自动展开节点数因 outer/rank 而增长
  （最大 case 展开 213 节点）。
- 诊断 case：rank=6、非最后轴 Gather K=70 必须抛 SystemExit，消息包含
  `layout_transpose`、`rank<=5`、`K=70`（不静默降级）。

本次结果（`tools/mlvenv/bin/python tools/test_xmnpu_onnx_gather_k64.py`）：
`RESULT 13/13 cases + diagnostic OK`。各类 case 均 `host interpret` 逐字节 OK；
例如 `k64_f16_rank4_regression` nodes 1->1 K=[64]；`k65_f16_rank1` nodes
3->4 K=[64,1]；`k70_f16_rank4_axis0_inner60` nodes 5->111 K=[64,6]；
`k130_i8_rank4_axis2_outer6_inner5` nodes 6->60 K=[64,64,2]；
`conv_f16_gather_h_k70` nodes 6->213 K=[64,6]。

Lead 独立 guard 复核（2026-12-24 11:50）：把 13 个测试 case 的生成 plan 逐个写到
`/tmp/gl64_plans/`，用临时 ELF root（硬链既有 `demo_add_f16_copy.elf`、
`demo_add_f32_copy.elf`、`demo_add_u8_copy.elf`、`elf30_gatherFloat.elf` 与
`conv_16x16_c16_oc16_3x3_f16.elf`，不新增 ELF）运行
`tools/mlvenv/bin/python tools/xmnpu_guard.py plan <plan> --summary --elf-root <tmp>`：
**13/13 strict PASS（errors=0）**，仅既有 stock plan baseline waivers，无新 waiver；
单例 summary 为 `planned_windows=1 errors=0 waived=163`。测试中每个展开后的 gather
均满足 `1 <= K <= 64`，未出现 `layout_*` 残留。

回归（同一工作树，收尾前）：

- `tools/test_xmnpu_onnx_gather.py --local-only`：12/12。
- `tools/test_xmnpu_layout_ops.py`：30/30（展开/API smoke）。
- `tools/test_xmnpu_onnx_conv.py`：9/9。
- `tools/test_xmnpu_onnx_slice.py`：8/8。
- `tools/test_xmnpu_lowering.py`：99 passed, 0 failed。
- `tools/test_xmnpu_noncnn.py`：52 passed, 0 failed（含 embedding_lookup 等编译+解释）。
- `tools/test_xmnpu_ir.py`：34/34 passed。
- `tools/test_xmnpu_guard.py`：ran=209 failures=0 errors=0 -> PASS。
- `tools/test_xmnpu_preflight.py`：Ran 65 tests -> OK。
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py`：26/26 PASS。

## 真机单窗验证（2026-12-24 12:22，lead；独立复核见 `notes/xmnpu-guard-review-gather-k64.md`）

- 候选：冻结 `k70_f16_rank4_1x1x1_outer_inner1`（dims `[1,1,1,16]`、Gather axis3、
  K=70 f16；产物目录
  `artifacts/xmnpu/p1_gather_k64/k70_f16_rank4_lastaxis/`，8 文件）。plan
  `8a4afa6f…` 为 4 节点/3 边，展开为 2 个既有 stock `gatherHalfTmaSt`（K=64、6，
  ELF `elf30_gatherFloat.elf` sha `9f607f81…`）+ 2 个既有 DemoAdd copy2d
  （`demo_add_f16_copy.elf` sha `0721c025…`）；无新 ELF/guard 规则/waiver。
- 专用 runner：`tools/xmnpu_p1_gather_k64_device.py`（720 行，sha256
  `2d41bdad2ad1bff51b5f2363095dea786e71ce11a2f3a0b518bca7f2e3344994`）与 host
  测试 `tools/test_xmnpu_p1_gather_k64_device.py`（376 行，sha256
  `4d0441a045c49858b89cb31492165f0b461900557b9fd08b906277c8992df1a4`，**25/25 PASS**）。
  kc-guard3 只读独立复核 **PASS**（未改文件/未触设备/未提交；详见审查笔记）。
- 窗口前检查：`--check` PASS `strict=True errors=0 warnings=0 infos=0 waived=163`；
  163 个 waiver 全为既有 baseline（32×`d54/02`、10×`d4c/06`、121×`d60`），
  `--no-waiver` 仍 FAIL errors=163，无 k70 专用 waiver；无历史
  `evidence_gather_k64_*`/FROZEN；远端 runner sha
  `ae37d85af7f25167094d3710db9df04b2908f7554603f44238d6fa18001cf50c`（171072 B，
  既有 v5safe 审阅版）与 `.devlock` 就位，设备 root/health 正常。
- 执行：`tools/mlvenv/bin/python tools/xmnpu_p1_gather_k64_device.py --run --confirm-window`
  （2026-12-24 12:22:12；远端脚本持 `.devlock`、`timeout 30`、3 个输入、只跑一次）。
  **PASS**：`attempts=1`、`retry=false`、`variant_switch=false`；adb_rc/runner_rc=0/0，
  runner 0.104 s；`out_Y.bin` 4096 B，前 140 B == expected（sha
  `289cbc11…`）、尾 3956 B 全零，`out_full_sha256=1bfb668b…`（注意 result 的
  `out_sha256` 是前 140 B 前缀哈希，`out_full_sha256` 才是全量）；health before/after
  ok、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、cleanup rc=0、无 FROZEN。
  证据：`artifacts/xmnpu/p1_gather_k64/evidence_gather_k64_20261224_122212/`。
- 边界：只证明这一个 f16 rank4 K=70 静态 case 在当前 runner/既有 stock ELF 上逐位；
  不证明其他 K>64 shape/i8、运行时索引 Gather、Scatter、通用 GEMM、TMA 计数循环或
  Gate M2；K>65535 / 非末轴 rank>5 限制、AB2b blocker、S1f 冻结、S1e NOT RUN、
  loop8/TMA 计数循环冻结均不变。

## 限制 / 未决

1. `K > 65535` 不支持：`layout_channel_concat` 的 `dst_c` 受 TMA u16 上限
   （MAX_DIM=65535），helper 会给出明确 SystemExit
   `Gather '...': K=... exceeds 65535 (layout_channel_concat dst_c TMA u16 limit); K>65535 is unsupported`。
   若后续模型需要超大 K，需要多级 concat 或直接 copy2d/split 的等价方案（不在 task-16 范围）。
2. 非最后物理轴且 rank>5 不支持：`layout_transpose` 只支持 rank<=5；helper
   给出明确 SystemExit `... needs layout_transpose (rank<=5); non-last-axis Gather with rank>5 unsupported`。
   最后轴 rank>5 不需要转置、代码路径可工作（本测试只覆盖 rank<=5）。
3. 仅覆盖 `tools/xmnpu_onnx_min.py` 这条 ONNX 前端路径的常量一维 Gather
   （f16/i8 表数据，索引为常量 initializer）；运行时 indices 的 Gather 属于
   P1 lowering 路径（前序任务已单独处理 i32/i64 运行时索引），本题没有改动
   importer v2/lowering/guard/ELF。已另案对上述 f16 K=70 单 case 完成一次真机单窗
   （见 §6），其余 case/运行时索引/通用路径未真机。
4. 展开节点数随 outer/rank/chunk 数增长（copy2d 节点），大 shape 时图规模和
   内存规划开销会增大；是否需要在布局层合并/优化留待后续性能工作。
5. 未新增 guard 规则：生成图的所有 gather 都满足既有 `K<=64` guard；guard
   回归 209/209。13 个生成 plan 以既有 stock ELF 做静态 guard strict PASS
   （见上），并在 12-24 12:22 对该冻结 case 做单窗真机 PASS（§6；无新 ELF，
   guard 策略未改）；不外推到其他 K>64 路径。

## 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_gather_k64.py
tools/mlvenv/bin/python tools/test_xmnpu_onnx_gather.py --local-only
tools/mlvenv/bin/python tools/test_xmnpu_layout_ops.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
tools/mlvenv/bin/python tools/test_xmnpu_p1_gather_k64_device.py
tools/mlvenv/bin/python tools/xmnpu_p1_gather_k64_device.py --check
# 已执行唯一单窗（evidence_gather_k64_20261224_122212）；不得重复 --run
# 失败/异常时不得换 timestamp 重试（FROZEN 须离线复核并另批 lead 窗口）
```
