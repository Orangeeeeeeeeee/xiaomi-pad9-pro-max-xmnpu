# Tile IR v1 `tile_reduce`（kb 行内 512-lane 归约内核 + 图节点）— kc-elem task-56

> 状态：**真机 PASS（修复后）**。15 例真机逐字节 PASS（连跑 3 次）；本地 15 例 + 9 拒例 PASS；
> 高频复测 80/80 PASS。ELF 已确定性落盘 `artifacts/xmnpu/tileir/reduce/`（14 个 + manifest.json）。
> guard：新 ELF 走 SHA 白名单（已提交 kc-guard，见 §5）；本地 QA 26/26、v1 22/22 不退化。
>
> 相关文件（写范围）：
> - `tools/xmnpu_tileir.py`（`_ReduceV2Emitter` + `reduce_v2` + `interpret_reduce_rows/buffer`）
> - `tools/xmnpu_tileir_ops.py`（`tile_reduce` 节点/校验/ELF/参考语义）
> - `tools/test_xmnpu_tileir_reduce.py`（15 例本地+真机、9 拒例、`--emit-elf`）
> - `tools/xmnpu_graph_compiler.py`（tileir 节点挂钩：L49 import TO、L574-575 收集/ELF 名、
>   L907-911 编译分支、L1097 return `tile_elf`、L1288-1290 解释分支、L1760 `--emit-elf`）
> - `notes/xmnpu-tileir-v1.md`（v1 pointwise 主体）；本文件为 reduce 专篇。
> - `artifacts/xmnpu/tileir/reduce/tile_*.elf` + `manifest.json`（14 + 1）。

## 1. 图节点 `tile_reduce`（GC → `xmnpu_tileir_ops`）

```
{"op": "tile_reduce", "in": ["x"], "out": "y",
 "in_dtype": "f32"|"f16", "out_dtype": "f32"|"f16",
 "kind": "sum"|"mean"|"max"|"min",
 "rows": R,                       # 或 "n": R*512；n 必须为 512 倍数
 "compute": "f32"|"f16",          # 默认 f32；f16 仅输入 f16；max/min 的 f16 只允许 f32 acc
 "stride_a": int (>=512, default 512),  # 输入行跨度（元素）
 "stride_c": int (>=1, default 1),      # 输出元素跨度（每行 1 个标量的间隔）
 "p6": float/f16,                # mean 必填：1/512 等；或 "params": {"p6":..,"p7":..}
 "p7": optional runtime scalar,  # 槽 7 原样传给 v14（未用）
 "width": 仅允许 512 或省略}      # 固定 512-lane
```

- 输入缓冲最低 `((R-1)*stride_a + 512) * elem_a` 字节；输出最低 `((R-1)*stride_c + 1) * elem_c` 字节。
  输出缓冲由 GC `init="out"`（0x55）初始化，内核只写每行 1 个标量，其余保持 0x55。
- 输入行内不足/尾部：内核固定读 512 元素；调用方需保证行带 padding 为恒等元
  （sum/mean=0、max=-inf、min=+inf）；TMA P1 尺寸 = 行跨度、P3 box = 512 元素，
  因此 `stride_a` 的 512 元素行必须落在输入缓冲内。
- 拒绝例（`test_xmnpu_tileir_reduce.py::local_checks` 9 条）：bad_n（非 512 倍数）、
  bad_width（width≠512）、mean_no_p6、bad_indt（u8 等）、bad_stra（stride_a<512）、
  two_in（必须单输入）、expr_bad（不接受 expr）、bad_f16acc（f16 输入+compute f16 的 sum）、
  bad_kind（prod 等）→ 抛 `TileOpError`/`TileIRError`。
- 语义（`TO.node_ref` → `T.interpret_reduce_buffer`）：
  - sum/mean：**树形 fold 次序**：shift=1,2,4,…,256（9 级）：`S_k[i] = op(S_{k-1}[i], S_{k-1}[i+shift])`，
    f32 累加或 f16 累加（每级按 compute dtype round），mean 最后乘 f32 `p6`（f32 乘，
    结果窄化到 out_dtype）；`p6` 为 float 时按 f16 窄化（如 1/512→1/512 的 f16 值）
    ——与 `_V1Emitter/presave` 的参数窄化规则一致（见 notes/xmnpu-tileir-v1.md §3.2）。
  - max/min：逐元素 max/min（f32 或 f16 比较；f16 输入 f32 acc 时先转 f32）。
  - 输出每行仅 lane 0（树根）；行 r 的输入行 = `r*stride_a` 起的 512 元素；
    输出偏移 = `r*stride_c` 元素。
  - 参考实现与设备判定：**逐字节一致**（`test_xmnpu_tileir_reduce.py` 对比
    `GC.interpret`/numpy 树形参考）。

## 2. 内核 body（`_ReduceV2Emitter`，v1 ABI）

- 前缀/后缀：stock DemoAdd 模板（`TILEIR v1` 布局的 55+45 words，P0 基线 guard 政策 finding 同 v1），
  presave 复制 v1 规则（param 窄化 → `movi_v(1, val)`/`sync` → `c00/50 slot6→r16`→
  `c00/20 r10 0x20806` 等）。
- ABI：`T.V1_ABI`：TMA desc slot 0/2/4（A、dummy B、C）+ u32 槽 6（p6）+ 7（p7）+ 8（0）。
  A 与 C 的 TMA 描述符均指向同一输入缓冲（C 的 box=1 元素/行，p1=`stride_c,R,1`；
  a20 只写 C 窗口 0x4000+ 的 SMEM，再由 TMA store 写回 `row*stride_c` 元素处）。
- body（f32 sum 112 words）：
  - head：`movi_v(1,0)`（lane 下标基）+ RAMP(`602/33`)→v0=i；保存 v12 = v0（**lane 下标**，
    因为 fold 会把 v0 当作 C 窗口偏移复用）；v8 = i*ea（`_scale_i` 1/2/4 字节）；
    `a00 T=8 reg=1`（读 A 行首 512 元素）→ SYNC4；v10 = 0x4000 + i*ec；v11=0x4000 等。
  - 9 级 fold（shift=1..256 即 `movi_v(2, shift*ec_comp)`）：
    每级：
    1. `v0 <- v10`（`movi_v(11,0); INT_ADD reg=0 src_a=10 src_b=11`）；`a20 reg=1`（T=0，把
       当前 v1 写到 C 窗口偏移 v0）；
    2. **SYNC7**（`d60/01 b5l=7`）+ **SYNC3**（`d60/02 b5l=3`）；← task-56 根因修复点（见 §3）
    3. `movi_v(2, shift*ec_comp)`；`INT_ADD reg=2 src_a=10 src_b=2`（v2 = v10 + shift*ec）；
       `a00 T=2 reg=2`（读 C 窗口上移位后的数据）；
    4. SYNC4；`ALU op reg=1 src_a=1 src_b=2`（树形合并到 v1）。
  - 尾部：v0 恢复为 lane 下标（`v0 <- v12`），`_scale_i(v11, ec)` 得到字节偏移
    `ec*i` 并 `v0 = v0 + v11` 后 `movi_v(11, 0x4000)` + 加法 → v0 = 0x4000 + ec*i；
    把 v1 写 C 窗口（`a20 T=0 reg=1`）；若 mean → 乘 p6（v13 来自 sreg 6 的 movi_s + vec_binary
    或 presave 的 vreg）；SYNC7 + SYNC3；末尾 `_scale_out`（f32→f16 等 CVT 758/744 规则同 v1）
    由后缀 TMA store（`c00/50` 读 arg slot 4 → C 描述符）完成。
- mean：p6 由 `movi_s(s6)`/预设 sreg 槽经 `602/14` 等加载（f32 `movi_s` 32 位），
  乘法在 ALU（`602/00`）做；p6 的 f16 窄化在 host 生成（`f16`→f32 宽度）。
- 2D stride：A 描述符 P1=`stride_a,R,1`（行跨度），P3=`512,1,1,1`（每块读一行 512 元素）；
  C 描述符 P1=`stride_c,R,1`，P3=`1,1,1,1`（每块写 1 标量）。`dispatch=R`（每行一个 block）。
- ELF：`tile_<func_hash>.elf`（函数名/ELF 名由 `(kind,in_dt,out_dt,compute,stride_a,stride_c,param 值)` 生成，
  确定性；同一 ELF 可含多 kernel 函数）；`--emit-elf DIR` 写 ELF+manifest。

## 3. 真机故障与根因（task-56 修复记录）

### 3.1 初始症状（修复前）
- 本地 15/15 PASS，但真机 `test_xmnpu_tileir_reduce.py --device-only` 3 例 FAIL（f32 sum rows=1/2 等）。
- 复测发现**非确定偶发**：`rand_strc`（f32 sum R=2, stride_c=3）约 5/20~1/4 运行在 **row1** 出错，
  错误值固定两种：`-26.125627517700195`(0xc1d10149) 或 `-31.48234748840332`(0xc1fbd9d9)；
  row0 始终正确；arange/red1/red3/red4/pw2 等数据少/结构不同用例 0/20~0/25 失败。
- 通过逐值反推（离线 numpy 模拟树形 fold 的每一级/每一 lane 读到什么值）唯一匹配出：
  - t1=-26.125628：第 6 级（shift=32）lane j=448 读 m=480 时读到的是 **S_4[480]（上一级 C 窗口内容）**
    而非 S_5[480]；
  - t2=-31.482347：第 9 级（shift=256）lane 0 读 m=256 时读到 **S_7[256]** 而非 S_8[256]。
- 结论：fold 内 `a20`（写 C 窗口）→ SYNC7 → `a00`（T=2 读 C 窗口）之间存在 **RAW 可见性竞态**：
  仅 SYNC7 时，偶发 a00 读到 a20 写入之前窗口内的旧值。
- 对照 stock：`elf56_unaryABSFloat.elf` 循环边界/结尾用 `SYNC7 + SYNC3`；全 corpus 唯一
  a20→a00 近邻（无其他中间 sync）模式在 `elf21_DecodeGRQ.elf`：a20@269 → **SYNC7 + SYNC3** → a00@277；
  `notes/xmnpu-isa-tile-smem.md`：SYNC3 `(b4=2,b5l=3)` 是 ALU/循环尾/存储完成同步点，
  SYNC7 `(b4=1,b5l=7)` 是 store 后同步点（模板点两者成对保留最安全）。
- 修复（`tools/xmnpu_tileir.py` `_ReduceV2Emitter` fold 内）：a20 后 `SYNC7` 紧跟一条
  `SYNC3`（`A.sync(0x02, 0, 0, 3)`），再进入 reload。其余 ABI/布局不变（body +9 words）。

### 3.2 修复后验证
- 高频复测：同一 `rand_strc` plan 循环跑 `dbg_loop2.py rand_strc 30` → **0/30 FAIL**；
  再 50 → **0/50 FAIL**（合计 0/80；修复前约 5/20~1/4 fail）。
- `tools/mlvenv/bin/python tools/test_xmnpu_tileir_reduce.py --device-only` 连跑 3 次：每次 **15/15 PASS**
  （每例真机单次执行：flock `/data/local/tmp/fsr4_npu/.devlock`、`timeout 20s`、runner
  `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run --plan ...`；与 `GC.interpret` 逐字节对比）。
- 本地：`--local-only` **15/15 PASS + 9 拒例 PASS**。
- 回归：`tools/test_xmnpu_tileir_ops.py --local-only` **22/22 PASS**（v1 pointwise 15 ELF 重 emit
  与 `artifacts/xmnpu/tileir/v1` 逐字节一致，未受 reduce 修改影响）；
  `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（total 35.5s）。
- 确定性：`test_xmnpu_tileir_reduce.py --emit-elf artifacts/xmnpu/tileir/reduce` 与再次
  emit 到 `/tmp/kc_reduce_repro` 逐文件 sha256 一致。

## 4. 用例清单（15 例，见 `tools/test_xmnpu_tileir_reduce.py::build_cases`）

| 用例 | 输入→输出 | kind | rows | compute | 备注 |
|---|---|---|---|---|---|
| sum_f16_f16_f32acc | f16→f16 | sum | 2 | f32 | |
| sum_f16_f16_f16acc | f16→f16 | sum | 2 | f16 | f16 累加每级窄化 |
| sum_f32_f32 | f32→f32 | sum | 2 | f32 | |
| max_f16_f16_f32acc | f16→f16 | max | 2 | f32 | |
| min_f16_f16_f32acc | f16→f16 | min | 1 | f32 | |
| max_f32_f32 / min_f32_f32 | f32→f32 | max/min | 2/1 | f32 | |
| mean_f16_f16_f32acc / mean_f32_f32 | → | mean | 2 | f32 | p6=1/512 / 1/512 f32 |
| mean_f16_p6_round | f16→f16 | mean | 2 | f32 | p6=0.001 测试 f16 窄化 |
| sum_f16_f32out | f16→f32 | sum | 2 | f32 | 输出 CVT |
| stra_sum_f16 | f16→f16 | sum | 2 | f32 | stride_a=600（2D 输入行跨） |
| strc_sum_f32 | f32→f32 | sum | 2 | f32 | stride_c=3（输出间隙 0x55） |
| rows1_sum_f16 | f16→f16 | sum | 1 | f32 | 单行 |
| chain_pw_reduce | f16→f16 | sum | 2 | f32 | `tile_pointwise(f16 clamp)→tile_reduce` 同图链 |

## 5. ELF 产物与 guard 状态

- 产物：`artifacts/xmnpu/tileir/reduce/`：14 个 `tile_<hash>.elf`（2768~4568 B）+ `manifest.json`
  （含每个 ELF 的 sha256/bytes/cases/funcs）。命令：
  `tools/mlvenv/bin/python tools/test_xmnpu_tileir_reduce.py --emit-elf artifacts/xmnpu/tileir/reduce`。
- `xmnpu_preflight.py artifacts/xmnpu/tileir/reduce --allow-waiver --summary` →
  修复后仍 **FAIL**（预期）：14 个未登记 SHA 的 policy findings
  `ISA_CTRL_UNVERIFIED x30`（d4c/06 stock 控制指令）+ `ISA_SYNC_UNVERIFIED x513`
  （SYNC4/SYNC7/SYNC3/SYNC 等 stock 同步形式，含新增 SYNC3）。
  这些是 stock DemoAdd 模板/已验证同步原语，无低层语义缺口；需 kc-guard 按 SHA 收录进
  `REVIEWED_P1_ELF_SHA256`/§9.15+（本笔记+真机证据+可复现命令已提供；见给 kc-guard 的消息）。
  （pointwise v1 模板契约 `tileir_pointwise_v1` 不覆盖 reduce body；v0 27 个 ELF 是 SHA 白名单。）
- 与 v1 的差异：body 9 级 fold 的 `SYNC7+SYNC3` 成对；guard 的 stock 同步recipe集合
  已有 `(1,7)`/`(2,3)`；如后续要做 reduce 模板契约可按 v1 范例扩展（不在 task-56 范围）。

## 6. 限制 / 未做

- 固定 512-lane 行宽（单 block 一行；W<512 或用 padding 恒等元；>512 多行/多块要 host 或 TileIR v2 循环）。
- 树形 fold 次序是确定的（9 级二分移位），与 numpy 顺序累加存在浮点差；参考即按此树形次序
  （`fold_ref`），真机与参考逐字节一致。
- max/min 的 f16 输入 f16 累加未开（要求 f32 acc）；mean 强制 f32 acc；
  rows 上限受 TMA u16 维度约束（R≤65535，`dispatch=R` → grid ≤65535；本测试 R≤2）。
- `stride_a` 需 ≥512 且输入缓冲覆盖 `(R-1)*stride_a+512`；行尾 padding 恒等元由调用方负责。
- 真机高频复测只在单个 plan（rand_strc）上做了 80 次；其余 14 例各 3 次全 PASS。

## 7. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_tileir_reduce.py --local-only     # 15 + 9 reject
tools/mlvenv/bin/python tools/test_xmnpu_tileir_reduce.py --device-only    # 15 真机（持锁/20s）
tools/mlvenv/bin/python tools/test_xmnpu_tileir_reduce.py --emit-elf artifacts/xmnpu/tileir/reduce
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only        # 22/22 v1 回归
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py              # 26/26 QA
tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/tileir/reduce --allow-waiver --summary
```
