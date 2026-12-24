# xmnpu P2 N0：reduce_anyd_v1 设计落地与本地验证（离线）

> 任务：lead 裁决（m11817/m11849）**方案 A**：先用图级组合（GC `compile_graph` + TileIR pointwise/reduce/copy2d/fill）
> 实现任意 D 的 row-wise reduce（sum/mean/max/min），f16/f32 输入→f32/f16 输出；**不改生产 GC/loopgen/guard，
> 不触设备**，为 kc-ir task-90（reduce 后端 / `tma_loop_v1`）提供可对拍的参考实现与 plan/ELF 生成器。
> 设计来源：`notes/xmnpu-p2-reduce-gemm-design.md` §2（本落地与其偏差见 §3）。
> 状态：**行带修复后真机 8/8 PASS（2026-12-22 18:37，含 rb2 R=600；`tile_1179fe1d8031.elf` 已由 kc-guard2 入册，
> preflight PASS，GC.interpret==numpy 参考==expected==真机 out 逐字节一致；task-97 完成）**。
> 历史：360/360 本地 + guard 入册/preflight PASS（§9.5）→ 真机 16:57–17:xx 跑 8 例 7 PASS + rb2 FAIL（§11）→
> 行带切分（406/406 本地，§12/§13）→ 18:37 复测 8/8 PASS（§11.1/§13.1）。
> 真机最小抽样 8 例已离线生成（`artifacts/xmnpu/p2reduce/device_candidates/` + `manifest.json`），
> 并已于 2026-12-22 18:37 完成 8/8 真机 PASS（行带化后，见 §11.1/§13.1）；
> `--device-run` 仅作后续复跑工具（内置 preflight 门禁，复跑需新窗口放行，见 §8/§9.2）。
> 最后更新：2026-12-24 11:20（lead 口径复核）。

## 1. 产物

| 文件 | 说明 |
|---|---|
| `tools/xmnpu_reduce_anyd.py` | N0 图生成/编译/参考/emit/CLI（新文件；import `xmnpu_tileir`/`xmnpu_tileir_ops`/`xmnpu_graph_compiler`，不修改它们） |
| `tools/test_xmnpu_reduce_anyd.py` | 本地测试 **406 项**（validate/参考手算/bit-exact 矩阵/行带 test_banding/plan 依赖/ELF 共享/emit/输入形式/E_ALIGN/device subset/manifest/device command plan/CLI；另含显式 `--device-run`） |
| `artifacts/xmnpu/p2reduce/local_tests.log` | 406/406 PASS 运行日志（2026-12-22 18:11；最终复核 `local_tests_final.log` 18:34 亦 406/406） |
| `artifacts/xmnpu/p2reduce/device_results/` | 18:37 真机 8/8 PASS 结果（summary.json / verify.json / 逐例 out_y.bin+runner.log；旧 16:57 失败结果归档在 `device_results_rb2_fail_20261222_1657/`） |
| `artifacts/xmnpu/p2reduce/device_candidates/` | 真机最小抽样 8 例离线产物（8 xkg + 8 in.bin + 8 expected.bin + 8 meta + 8 ELF + 8 recipe + `manifest.json`，~1.5MB；未触设备） |
| `notes/xmnpu-reduce-anyd.md` | 本文件 |

文件 sha256（2026-12-22 18:11 行带/device-run 退出码修复后；manifest `module_sha256` 同）：
- `tools/xmnpu_reduce_anyd.py` = `9d25c56904ec4a74292b29984ef11ebbc5f893177f5db426533465d681f058b7`
- `tools/test_xmnpu_reduce_anyd.py` = `e8a88870ff620f8a892a4faa74951711df2ef95b0d245f5cf1b90079e941187f`
- 共享只读依赖：GC `cb4d5ffb4b74…`、tileir `c92ae24ee2b2…`、tileir_ops `9d6be9073988…`（本线未改）。
- 未修改任何已跟踪的生产文件（`git status` 仅新文件未跟踪；GC/tileir/tileir_ops mtime 保持 10:26/23:24/10:59；guard 被 kc-guard2 并发更新中）。

## 2. API 与语义

```python
import xmnpu_reduce_anyd as RA
geo = RA.validate(R, D, dtype="f32", kind="sum", out_dtype=None, stride_a=None)
res = RA.run_local(R, D, x, dtype="f32", kind="sum", out_dtype=None, stride_a=None)
# res: dict(info, compiled, ir, out(np[R] out_dtype), out_bytes, ref, ref_bytes, match, out_buf, plan)
RA.emit(R, D, out_dir, x=x, ..., tag=None)   # 写 <tag>.xkg / <tag>.elf / <tag>.in.bin / <tag>.expected.bin / <tag>.meta.json
ir, info = RA.make_ir(R, D, ...)             # GC IR（可交给 GC.compile_graph/interpret 或 kc-ir 复用）
# validate(..., check_tail_align=True) 默认强制 tail copy2d dst 偏移对齐（16B）；仅 reference 内部用 False
# test_xmnpu_reduce_anyd.py --emit-device-subset DIR   离线生成 8 例真机抽样 + manifest.json（不触设备）
ref = RA.reference(x, R, D, dtype=..., kind=..., out_dtype=...)  # 独立 numpy 参考（(R,) out dtype）
```
CLI：`tools/mlvenv/bin/python tools/xmnpu_reduce_anyd.py --R 3 --D 700 --dtype f16 --kind mean --out-dtype f32 --seed 7 [--emit-dir DIR]`。

- 支持：`dtype∈{f16,f32}`、`kind∈{sum,mean,max,min}`、`out_dtype∈{f16,f32}`（默认=dtype；混合如 f16→f32、f32→f16 均可）、
  `stride_a≥D`（带 padding 列；仅前 D 列参与）。
- 参考公式（与 `tileir.py` 语义一致）：
  - 每行按 512 列分块 `C=ceil(D/512)`，尾 `tail=C*512-D`；有效列保留原值，尾部补恒等元：
    sum/mean 补 `+0.0`（f32 运算）；max 补 `-FLT_MAX`(f32)/`-65504`(f16)；min 补 `+FLT_MAX`/`+65504`；
  - 块内：宽 512 的**相邻配对 9 级加法树**（`512→256→…→1`，逐级 f32 舍入；f16 输入先升 f32）；
  - 块间：`C` 个 partial 按**平衡树**相邻配对组合（奇数轮空 carry），顺序确定；
  - mean：最后乘 `np.float32(1.0/D)`（`1/D` 用 f64 求值后舍入 f32，与 `T.c` 序列化一致）；
  - 输出 cast：最终 f32→out_dtype（f16 为 RNE）。
- `E_*` 诊断：`E_R`（R∉[1,65535]）、`E_D`（D∉[1,262144]）、`E_DTYPE`、`E_KIND`、`E_OUT`、`E_STRIDE`、
  `E_STRIDE_U16`（见 §3）、`E_ALIGN`（见 §7.2）、`E_NAME`、`E_EMIT`、`E_XTYPE/E_XSHAPE/E_XBYTES/E_NONFINITE`。

## 3. 图结构（GC IR → plan/ELF）

节点（单张 IR，所有 `buf`/`node` 交给 `GC.compile_graph`；[buf] 为分配缓冲）：

1. **identity 常量（仅 tail>0 且 max/min）**：`[y__ident]`（out，R*tail*ea）由 `tile_pointwise` 填充：
   `rows=R, width=tail, stride_a=tail, stride_c=tail, expr = add(ld(a), c(ident))`，输入 `[y__dummy]`（zero；值为 0，add 后为常量 ident；不写纯常量 expr 以满足 TileIR v1 校验）。
2. **valid copy2d × C**：`x → [x__c{c}]`（zero；R*512*ea）：
   - `R==1`：`rows=1, copy=w_c, src_off=c*512, src_row=512, dst_off=0, dst_row=512`（`single_row` 模式）；
   - `R>1`：`rows=R, copy=w_c, src_off=c*512, src_row=stride_a, dst_off=0, dst_row=512`（`row_strided` 模式）。
3. **tail copy2d（仅 tail>0 且 max/min）**：`y__ident → x__c{C-1}`，`src_off=0, dst_off=w_last, rows=R, copy=tail, src_row=tail, dst_row=512`。
   - sum/mean 的尾零**不建节点**：`x__c` 缓冲 init=`zero`，copy2d 只写前 `w_c` 列，尾部保持 0。
4. **块 reduce × C**：`tile_reduce`：`in=[x__c{c}]`，`out=y__p{c}`（out），`in_dtype=dtype, out_dtype=f32, compute=f32, kind=(sum|max|min), rows=R, stride_a=512, stride_c=1, n=R*512`；mean 的 reduce 节点用 sum。
5. **combine 平衡树（C>1）**：相邻配对 `C → ceil(C/2) → … → 1`（奇数末项 carry 直接作下一轮输入、不建节点）；每个节点 `tile_pointwise`：
   `rows=Rb, width=512, stride_a=stride_c=512, in/out f32, expr = add/max/min(ld(a), ld(b))`；输出 `y__m{r}_{i}`（out）。
6. **final**：`tile_pointwise`：`rows=Rb, width=512, stride_a=stride_c=512, in f32, out_dtype=out_dtype`；
   sum/max/min：`expr = ld(a)`；mean：`expr = mul(ld(a), c(float(np.float32(1.0/D))))`；输出 `y`（out；GC 自动 `add_buf` 到 `max(输入缓冲+4096, R*ea)`，实际输出为 `y[:R*ea]`）。

其中 `Rb=ceil(R/512)`，`w_c=min(512, D-c*512)`，`w_last=D-(C-1)*512`。
节点数：**`nodes = 3*C + 2*has_ident`**（valid copy `C` + reduce `C` + combine 树 `C-1`（C>1）+ final `1`；`has_ident` = tail>0 且 max/min 时 fill+tail copy `2` 个）。
GC 自动建依赖边（copy 串行链 `copy_last`、fill→tail copy、copy→reduce、partial→combine→final）；`_check_plan_order` 在测试中按 plan 校验所有输入写者可达、同缓冲多写者按 plan 序可达。

内存/规模：`x__c` 每块 `R*512*ea`（R 大时为大头；N0 不做行带切分）；`x` 输入缓冲 `((R-1)*stride_a+D)*ea + 4096`（GC `add_input` 约定）。
最大用例 R=1,D=262144：C=512、1536 节点、plan 解析/本地仿真 0.31s、ELF 6016B。

## 4. **与设计 §2.1/§2.4 的偏差：TMA u16 行跨度限制（重要）**

`notes/xmnpu-layout-ops.md:96`：copy2d 的 TMA 维度字段是 u16（`rows/src_row/dst_row ≤ 65535`）；`tools/xmnpu_tileir.py`
（`MAX_ROWS=65535`，`_validate_v1` 对 `stride_a/b/c > 65535` 报 `exceeds TMA u16 limit`；`tileir_ops._row_view_nd`/reduce 同）同样拒绝。
因此**设计 §2.1 “D≤262144 任意 R” 在 N0 图级组合下不可实现**（copy2d row-strided 要求 `src_row=stride_a≤65535`；reduce 节点也要求 `stride_a≤65535`）。
落地约束（`validate` 强制执行，确定性报错 `E_STRIDE_U16`）：

| 情况 | 允许 | 实现 |
|---|---|---|
| `R == 1` | `D ≤ 262144`（`C≤512`），`stride_a` 任意（不用行步长，`src_row=512`） | `copy_mode="single_row"`：每次 copy2d `rows=1`（`src_row=512` 占位），`src_off=c*512`；TMA u16 字段均 ≤512 |
| `R > 1` | `stride_a ≤ 65535`（连续输入即 `D ≤ 65535`，`C≤128`） | `copy_mode="row_strided"`：copy2d `rows=R, src_row=stride_a`；reduce `stride_a=512` |
| `R > 1` 且 `stride_a > 65535` | 拒绝 | `reduce_anyd[E_STRIDE_U16]: ...`（msg 说明证据与后续路径） |

后续路径（不在 N0 范围，供 kc-ir task-90/后续参考）：① 行带/逐行展开（外层按 ≤32 行分带，多个 copy+tile 节点，plan 体积增大、仍需保证行跨度或单行模式）；
② 把 `src_row` 行跨度移入 TMA-in-loop / `tma_loop_v1` 模板（loop 迭代 + 描述符更新），或 ③ 对 D>65535 且 R>1 先做带 padding 的宽行到窄行 copy 重排（额外缓冲）。本次未实现，N0 只覆盖上表。

## 5. ELF 生成/共享与确定性

- `tileir_ops.write_tile_elf(compiled, out_dir)` 生成 `tile_<md5(sorted key...)[:12]>.elf`；内核函数名 `tile_<md5(canonical_key)[:10]>`，同 key 去重。
  ELF 函数集合仅由 **`(R, tail, dtype, kind, out_dtype)`** 决定（与 D、C 无关）：
  - reduce 核 `(R, stride=512, kind, dtype→f32)`；combine 核 `(Rb, expr=add/max/min)`；final 核 `(Rb, expr=ld/mul(1/D), out_dtype)`；
  - `tail>0 且 max/min` 额外一个 fill 核 `(R, tail, strided, expr=add(ld,c))`；
  - 因此 D 变化但同 R、同尾宽共享 ELF；无尾（D%512==0）时 D 只改节点数/plan，不改 ELF；不同 R、dtype、kind、out_dtype 均产生不同 ELF（final 或 reduce key 变）。
  - 确定性：同参数两次构建 `plan_sha256`/`elf_sha256`/`elf_name` 完全一致（测试覆盖）。
- 样例（2026-12-22；sha 前 12 位）：

| R,D | dtype | kind→out | C | tail | Rb | nodes | kernels | ELF (B) | elf sha | plan sha |
|---|---|---|---|---|---|---|---|---|---|---|
| 1,262144 | f32 | sum→f32 | 512 | 0 | 1 | 1536 | 3 | `tile_0136a0c71611.elf` 6016 | `8ca75ea2369b` | `b91c196abbbd` |
| 1,262144 | f16 | mean→f32 | 512 | 0 | 1 | 1536 | 3 | `tile_4226b52c091a.elf` 6016 | `219b0b62c5f3` | `fe2cd0197485` |
| 2,65535 | f32 | sum→f32 | 128 | 1 | 1 | 384 | 3 | `tile_1b19a00fb773.elf` 6016 | `020ae90c3c78` | `1a8b1353cf12` |
| 4,1000 | f32 | max→f32 | 2 | 24 | 1 | 8 | 4 | `tile_b95fe694f94b.elf` 7464 | `99b9febe8d9d` | `ff4026b6dc53` |
| 4,1024 | f32 | sum→f32 | 2 | 0 | 1 | 6 | 3 | `tile_63ea5a9f2029.elf` 6016 | `2405efb07e5b` | `867e49c5445d` |
| 7,1000 | f16 | mean→f32 | 2 | 24 | 1 | 6 | 3 | `tile_9e5a3186fd06.elf` 6016 | `a156da265837` | `f9e2a49b7e36` |
| 600,512 | f32 | sum→f32 | 1 | 0 | 2 | 3 | 2 | `tile_69281184bb4f.elf` 4568 | `21a181abb58e` | `d0090cf008dc` |
| 513,600 | f16 | mean→f32 | 2 | 424 | 2 | 6 | 3 | `tile_c4e6ff3b0504.elf` 6016 | `4640726bfe9e` | `581aa86e825a` |

（方案 A：每个 `(R, tail, dtype, kind, out_dtype)` 新 ELF 按其 sha 入册；无尾时同 R 的一组 D 共享同一 ELF，数量远小于逐 shape。）

## 6. 本地验证

- `tools/mlvenv/bin/python tools/test_xmnpu_reduce_anyd.py --local-only` → **406/406 PASS，0 FAIL（~3.9s）**（2026-12-22 18:02 行带/rb2 修复后；此前 360/360）；日志 `/tmp/kcelem_reduce_t.log`。
  - 30 例 bit-exact 矩阵：R=1..513/600、D=1..262144、尾 0/1/7/24/300/424/511、C=1/2/3/128/512、stride_a=333/344、f16/f32、sum/mean/max/min、混合 out_dtype；
    每例校验 `out_bytes==ref_bytes`（bit-exact）、几何/节点数/combine 数/ELF 核数/plan 依赖序。
  - 参考手算对拍：独立逐标量实现 `_manual_reduce`（手写 9 级配对树+块间平衡树）与 `reference()` 在 D=513 f32 mean、D=700 f16 sum/max/min（f32/f16 输出）逐字节一致。
  - 定向：max 全负（尾 `-FLT_MAX` 不污染）、min 全正（尾 `+FLT_MAX`）、sum/mean 尾零、R=1 大 D、padding 列 NaN/1e30 不影响结果、输入 bytes/前缀/超长/ndarray (R,stride_a) 形式。
  - plan 结构：fill→tail copy、valid copy(last)→tail copy、copy→reduce、reduce→combine、combine→final 边存在；subbuf 别名恰为 tail copy 的 src(父 x) 与 dst(父 x__c1, off=w_last*ea)；缓冲 init/size；C=1 sum 无 fill/无 tail copy/无 alias。
  - ELF 共享/区分、确定性、emit 产物（plan 无 hex init、input bin 前缀、expected 字节、meta、ELF sha/文件名一致、plan 与 run_local 相同）、错误路径、CLI 子进程 smoke。
  - E_ALIGN（69 项新增）：tail copy dst 偏移 `w_last*ea%16!=0`（如 D=1000 max f32 tail=24 对齐 PASS；D=1016 f32 tail=8→32B PASS、D=1005 f32 tail=13→52B 失败；f16 tail=408→816B PASS、tail=401→802B 失败；D=513 sum out f16 tail copy 不建故不检查），带 `check_tail_align=False` 时参考语义不变；错误消息含 `E_ALIGN`、`w_last`、`tail_dst_off` 与对齐要求，且 validate/run_local/emit/CLI 路径一致先行报错。
  - device subset（`test_device_subset`）：8 例生成/自洽/sha/无 hex/覆盖组合/manifest roundtrip PASS。
  - device command plan（`test_device_command_plan`）：8 执行/26 push（8 ELF+2 stock copy+8 plan+8 in）、每条 flock/timeout/`--elf-dir ..`/`../../xmnpu_kgraph_run`/`.devlock`；当前未入册时 `--device-run` 因 preflight FAIL 拒绝执行（不触设备）PASS。
- 仓库本地 QA：`tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（37.5s，未受影响）。

## 7. 真机前必须处理（本次未触设备）

1. **guard 白名单/模板契约（已解决，kc-guard2，2026-12-22 16:23）**：kc-guard2 已按 task-98/lead 裁决的“最简合规路径”把 8 个新 ELF 的精确 SHA 入册（`tools/xmnpu_guard.py` 16:23；记录见 notes/xmnpu-guard.md §9.40；旧 task-56 reduce ELF 同走精确 SHA 先例），16:25 `--allow-waiver` preflight PASS（§9.5）。plan/ELF 由冻结的 GC/TileIR 生成（文件未被本线修改）。以下为入册前的诊断历史：
   - 已发给 kc-guard2：8 个新 ELF wrapper sha（§9.3）、16 个唯一 kernel 文本规格（`manifest.json` 的 `unique_kernels`/`unique_elfs`；含 `tir` 规范键与 abi/info/arg/dsmem/words/text_sha256），6 个 kernel 文本与已入册旧 reduce 核完全相同（sha `55765b18…`/`15f2b548…`/`616f0b10…`），10 个为新文本（final load/fill/combine/等）。
   - 现状 preflight（15:00，`--allow-waiver`）：8 个 plan + 8 个新 ELF 全 FAIL、2 个 stock `demo_add_*_copy.elf` PASS。错误码：
     - 新 ELF：`TEMPLATE_BODY`×1 + `TEMPLATE_SYNC`×1（`ELF_TILEIR_PROVENANCE_MISMATCH` 的结构检查 `_tileir_structural_into` 只按 TileIR v1 pointwise 语法校验所有动态 `tile_<12hex>.elf`，reduce 核（stock DemoAdd prefix/suffix + 生成 body）不符合该 pointwise grammar；旧 registered reduce 是单 kernel `reduce_*.elf` 走 SHA 白名单而非动态 provenance）；另有 policy 级 `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED`（旧 reduce 同样存在，靠 waiver 降级）。
     - 新 plan：合并引用 ELF 的模板错误（`TEMPLATE_BODY`/`TEMPLATE_SYNC` 各 1）+ 同 policy 错误；plan sha 未入册也是新 sha（需 kc-guard2 决策：登记 plan sha 或依赖 ELF 入册后自动 PASS）。
   - 与 kc-guard2 待对齐：① 让动态 ELF provenance/模板 contract 支持 reduce 核（或对已审 reduce ELF 按 SHA 豁免结构语法但保留 provenance replay 校验）；② 入册 8 个 ELF sha + 8 个 plan sha（或说明 plan sha 无需入册）；③ 8 个 ELF 的 `recipe.json` 侧车由 `tileir_ops.write_tile_elf` 生成，可验证 byte-exact builder provenance。
2. **tail copy2d 的 dst subbuf 对齐已收紧为 E_ALIGN（默认强制，已实现）**：GC 对 tail copy 生成 `subbuf x__c{C-1}__c<idx>_s0_dst <parent> w_last*ea`（`w_last*ea` 字节偏移）。
   - 证据：`tools/xmnpu_kgraph_run.cpp:1220-1240` subbuf 仅 va+off 无对齐检查；`build_tma_desc`（587-625, 704-716）desc base = `va & 0xffffffffff`；GC copy2d（`xmnpu_graph_compiler.py:640-705`）无对齐检查；rowfallback 真机证据：`pl1_row_param` p 别名 8/16/24B 偏移真机 PASS、a/c 16B 代数保守要求。为闭环保守约束，N0 默认要求 tail copy dst 偏移 `w_last*ea %16==0`，不满足报 `E_ALIGN`；`check_tail_align=False` 仅供 reference/内部测试。8 例抽样均满足：tail24 f32→96B；min f16 tail=408→816B；sum f16 out tail=511 不建 tail copy。
3. **sum/mean 尾部零依赖缓冲 init=zero**（GC/runner buffer 语义）；max/min 尾部由 fill+tail copy 显式写入。
4. **输出比较范围**：只保证 `y[:R*ea]`；`y` 剩余（GC 容量对齐/Rb*512 尾部）由 GC interpret 的 0x55 或未初始化值决定，真机对拍按 R*ea 截断（manifest `run_contract` 已写明）。
5. **emit 输入填充**：`x.in.bin` 由 `emit` 按 GC 缓冲 size 补零（`run_local` 的 `compiled["bufs"]["x"]["size"]` 可能含 +4096），runner `--in-file` 期望同 size；与 GC `--emit-in-files` 约定一致。
6. 图规模上限提示：C=512 时 1536+ 节点；runner instantiate 与 plan 大小需在真机前评估（N0 未测）。
7. **guard 文件正在被并发更新**（`tools/xmnpu_guard.py` 14:36、`notes/xmnpu-guard.md` 14:50）；本线只读必要时不写 guard，入册由 kc-guard2 执行。

## 8. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_reduce_anyd.py --local-only
tools/mlvenv/bin/python tools/xmnpu_reduce_anyd.py --R 7 --D 1000 --dtype f16 --kind mean --out-dtype f32 --seed 7
tools/mlvenv/bin/python tools/test_xmnpu_reduce_anyd.py --emit-device-subset artifacts/xmnpu/p2reduce/device_candidates
tools/mlvenv/bin/python tools/test_xmnpu_reduce_anyd.py --device-dry-run    # 打印 26 push + 8 执行命令（不触设备）
tools/mlvenv/bin/python tools/xmnpu_preflight.py --allow-waiver --summary artifacts/xmnpu/p2reduce/device_candidates
# 入册且 preflight PASS 后（需 lead 窗口）：显式 --device-run（脚本先跑 preflight，失败即拒绝）
tools/mlvenv/bin/python tools/test_xmnpu_reduce_anyd.py --device-run --device-out artifacts/xmnpu/p2reduce/device_results
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

## 9. 真机最小抽样 8 例（离线候选，未触设备）

`test_xmnpu_reduce_anyd.py --emit-device-subset artifacts/xmnpu/p2reduce/device_candidates` 产出（所有产物可由 `test_device_subset` 重新生成并验证）：

| tag | R,D | dtype | kind→out | C | tail | Rb | nodes | ELF (B) | ELF sha256[:16] | plan sha256[:16] | 覆盖 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c1_sum_f32 | 1,512 | f32 | sum→f32 | 1 | 0 | 1 | 3 | tile_9f61fa0300b5.elf 4568 | 7f994669a3cb8321 | 581aa86e825a? | 最小 C1/R1/single_row 基线 |
| c1_f16in_sum | 4,512 | f16 | sum→f32 | 1 | 0 | 1 | 3 | tile_9c3cf5b0eef5.elf 4568 | 8de7d554af8ece69 | | C1 f16 输入+混合 out f32 |
| c2_sum_f32 | 4,1024 | f32 | sum→f32 | 2 | 0 | 1 | 6 | tile_63ea5a9f2029.elf 6016 | 2405efb07e5b4f20 | 867e49c5445d408e | C2 无尾 combine+final |
| c2_sum_tail_outf16 | 2,513 | f32 | sum→f16 | 2 | 511 | 1 | 6 | tile_75c5e1414e8a.elf 6016 | 52ee9fdbb8d769bf | 9bd573f20a7517e8 | 尾 511 不建 tail copy；out f16 |
| c2_max_f32_tail24 | 4,1000 | f32 | max→f32 | 2 | 24 | 1 | 8 | tile_b95fe694f94b.elf 7464 | 99b9febe8d9ddc00 | ff4026b6dc53 | 尾 24、对齐 96B；fill+tail copy |
| c1_min_f16_tail | 3,104 | f16 | min→f32 | 1 | 408 | 1 | 5 | tile_01030a01da8b.elf 6016 | 4a0e22feeaa3446e | | f16 min 恒等元 + 尾 408（816B 对齐）+混合 out f32 |
| c2_mean_f16 | 7,1024 | f16 | mean→f32 | 2 | 0 | 1 | 6 | tile_fbc672974f9b.elf 6016 | f42c6864c59b44ca | fee9180579100748 | mean 乘 1/D + f16→f32 |
| rb2_sum_f32 | 600,512 | f32 | sum→f32 | 1 | 0 | 2 | 452 | tile_1179fe1d8031.elf 4568（行带后；旧 69281184bb4f 3 节点已被替换） | 63c97285577acb46 | 899e2b8ef783b1c4 | R=600>7 行带 150 bands（band_rows=4，dispatch≤4）+ 前 R 有效；真机 7/8 PASS 时旧 rb2 FAIL，见 §11–§13 |

（`plan sha256[:16]` 留空的列以 `manifest.json` 为准；完整 sha256/大小/节点/subbuf 见 manifest。）

### 9.1 manifest 结构与约定
- `version=reduce_anyd_device_subset_v1`；`module_sha256`（两工具文件）；`counts={cases:8, unique_elfs:8, unique_kernels:15}`（行带后：rb2 复用 rows=4 reduce 核 `tile_f1f6acc849`，旧 rows=600 核 `tile_d9d265f3b7` 不再出现；manifest 另含每例 banding 元数据）。
- `unique_elfs`：ELF 文件名 → {sha256, bytes, kernels, kernel_text_words, kernel_text_sha256, case_tags}。
- `unique_kernels`：kernel 名 → {elf, text_bytes, words, text_sha256, abi, info, arg_bytes, dsmem, tir(规范键), case_tags}。
- `cases[]`：完整 plan/file/sha/bytes/nodes/subbufs、elf、input（file_sha256/xbuf_sha256/buffer_size）、expected（out_buffer_size/values_hex 前 64B）、几何/C/tail/Rb/has_ident/tail_dst_off_bytes/tail_dst_aligned。
- `run_contract`：对拍 out_y.bin 前 `len(expected.bin)` 字节；input 用 `--in-file x:<tag>.in.bin`（已按 x buffer size 零填充）；ELF dir 放唯一 ELF；真机前提 guard2 入册 + preflight PASS + lead 窗口 + `.devlock` + timeout + `su -c`。

### 9.2 真机调用模板（待入册/放行后执行；本线未触设备）

已封装为 `test_xmnpu_reduce_anyd.py --device-dry-run`（打印 26 push + 8 条 su/flock/timeout 命令，不触 adb）与 `--device-run`（先跑 preflight，FAIL 拒绝；逐例 push → `su -c "{ flock -x 0; cd ...; LD_LIBRARY_PATH=... timeout 30 ../../xmnpu_kgraph_run --plan ... --elf-dir .. --in-file x:... --out-file y:out_y.bin; } 0< /data/local/tmp/fsr4_npu/.devlock"` → pull out_y.bin → 前缀逐字节对比 → `device_results/summary.json`）。手动等价命令：
```bash
# 设备侧目录（示例）：/data/local/tmp/fsr4_npu/xmnpu/p2reduce/<tag>（runner 在上级 xmnpu/）
adb -s 192.168.233.158:5555 push <tag>.xkg <tag>.in.bin <唯一 ELF 若干> /data/local/tmp/fsr4_npu/xmnpu/p2reduce/<tag>/
adb -s 192.168.233.158:5555 shell su -c "{ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu/p2reduce/<tag> && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 timeout 30 ../../xmnpu_kgraph_run --plan <tag>.xkg --elf-dir . --in-file x:<tag>.in.bin --out-file y:out_y.bin; } 0< /data/local/tmp/fsr4_npu/.devlock"
adb -s 192.168.233.158:5555 pull /data/local/tmp/fsr4_npu/xmnpu/p2reduce/<tag>/out_y.bin .
# 对比：out_y.bin[:len(expected.bin)] == expected.bin（逐字节）；记录 sha256 与运行日志
```
（runner ELF 解析：`--elf-dir` 指向候选目录；`demo_add_f32_copy.elf`/`demo_add_f16_copy.elf` 已在 `artifacts/xmnpu/tile/elfs/`，需一并 push 或由 runner 解析根目录。）

### 9.3 新 ELF wrapper sha256（前 16 位；全量见 manifest）
`01030a01da8b=4a0e22feeaa3446e`、`63ea5a9f2029=2405efb07e5b4f20`、`1179fe1d8031=63c97285577acb46`（行带后 rb2；旧 `69281184bb4f=21a181abb58e30d0` 已从候选目录移除且不应再入册/使用）、`75c5e1414e8a=52ee9fdbb8d769bf`、`9c3cf5b0eef5=8de7d554af8ece69`、`9f61fa0300b5=7f994669a3cb8321`、`b95fe694f94b=99b9febe8d9ddc00`、`fbc672974f9b=f42c6864c59b44ca`。

### 9.4 本地验证与 guard 状态（2026-12-22 15:14；16:25 更新见 §9.5）
- `test_xmnpu_reduce_anyd.py --local-only`：**360/360 PASS**（含 E_ALIGN、device subset 生成/自洽、device command plan、preflight 拒绝门测试；~2.7s）。
- 仓库 QA **26/26 PASS**（15:08 复跑，38.5s；含 fsr402_full/fast）。
- `--device-dry-run` 输出 8 例/26 push；入册前 `--device-run` 被 preflight FAIL 拒绝（未触设备；该拒绝门已由测试覆盖）。
- 入册前 preflight（15:00，`--allow-waiver`）：8 个新 plan/ELF FAIL、2 个 stock copy ELF PASS，原因见 §7.1（历史）。
- 已发送给 lead/kc-guard2 的入册请求：ELF ×8（§9.3）+ 16 kernel 文本规格（manifest）+ reduce 模板 contract/provenance 处理。

### 9.5 guard 精确 SHA 入册与 preflight PASS（2026-12-22 16:25，未触设备）
- kc-guard2 在 `tools/xmnpu_guard.py`（16:23 版）把 §9.3 的 8 个 ELF 按精确 SHA 入册（task-98/lead 裁决的最简合规路径；旧 task-56 reduce ELF 同先例；`notes/xmnpu-guard.md` §9.40）。本线未改 guard/plan/ELF。
- `tools/mlvenv/bin/python tools/xmnpu_preflight.py --allow-waiver --summary artifacts/xmnpu/p2reduce/device_candidates` → **PASS rc=0**（16:25、16:26 两次）：`targets=16 (plans=8 elfs=10) unwaived_errors=0 unwaived_warnings=0 waived=1004 missing=0`。
  - 8 plan 全 PASS（errors=0；ELF refs 3/5/8/6/6/6/6/3 均存在，waived 60/71/82/…）。
  - 8 新 ELF 全 PASS（errors=0；warnings/waived 49/60/71 均为 policy-only ISA_CTRL_UNVERIFIED(d4c/06)+ISA_SYNC_UNVERIFIED；与旧入册 reduce 同类）；2 个 stock `demo_add_{f16,f32}_copy.elf` PASS（waived=11）。
  - 证据日志：`artifacts/xmnpu/p2reduce/preflight_pass.log`（16:26 复跑保存）。
- 真机执行命令（仅 lead 批准窗口后运行，内置 preflight 门禁）：`tools/mlvenv/bin/python tools/test_xmnpu_reduce_anyd.py --device-run --device-out artifacts/xmnpu/p2reduce/device_results`。

## 10. kc-asm 独立复核 E_ALIGN（2026-12-22 15:10，本地，未触设备）

复核对象：`tools/xmnpu_reduce_anyd.py` 的尾恒等元子缓冲 16B 对齐规则（kc-elem 实现，本次未改其代码）。

1. **规则与理解一致**：`has_ident = (tail > 0 and kind in (max,min))`；tail copy2d 必然 `dst_off=w_last>0`，
   故 GC `copy2d` 会生成 `subbuf ... x__c{C-1} w_last*ea` 别名（TMA 描述符基址 = 父缓冲 VA + `w_last*ea`，
   runner 只做 `va+off`）。`validate(check_tail_align=True)`（默认，`make_ir`/`run_local`/`emit`/CLI/compile 全走）
   要求 `w_last*ea % 16 == 0`，否则报 `E_ALIGN`；`reference` 内部 `check_tail_align=False` 仅纯数学对拍，
   不用于编译/emit。规则是**保守安全约束**（16B 对齐的 a/c 行别名已有真机证据；p 行参 8B 证据不适用于此），
   不是硬件已证实必须 16B 的断言。
2. **独立矩阵（560 例）**：`R∈{1,2,3,4,7}` × `D∈{1,2,4,8,12,16,100,104,512,513,516,700,1000,1024}` ×
   `dtype∈{f32,f16}` × `kind∈{sum,mean,max,min}`：**450 接受 / 110 拒绝**；所有应拒例均被
   `validate`/`make_ir`/`run_local` 以 `E_ALIGN` 拒绝（消息含 `w_last*ea` 字节偏移明细），
   `reference` 仍可算；所有接受例 `has_ident` 时 `tail_dst_off_bytes %16==0`，且 `dst_off=w_last` 对应
   `tail_dst_off_bytes=w_last*ea`。边界：f32 `w_last=4`（16B）接受、`w_last=3`（12B）拒绝；
   f16 `w_last=8`（16B）接受、`w_last=7`（14B）拒绝；`D%512==0` 时 `tail=0, has_ident=False` 不限；
   sum/mean 不建 tail copy（尾零由缓冲 `init=zero`），不限对齐。
3. **plan 级验证**：对 `(4,516) f32 max`、`(7,1000) f16 max`、`(3,104) f16 min`、`(4,1000) f32 max`、
   `(2,704) f16 min`、`(4,513) f32 sum` 编译并检查全部 `subbuf`：接受例全部偏移 `%16==0`；
   例 `x__c1__c3_s0_dst x__c1 976`（f16 976B）、`c1_min_f16_tail` off=208、
   `c2_max_f32_tail24` off=1952。绕过校验（仅本地 monkeypatch `check_tail_align=False`）编译
   `R=2,D=513,f32,max` 确实生成非对齐别名 `subbuf x__c1__c3_s0_dst x__c1 4 4092`，证明该拒绝点与
   GC copy2d/plan 行为吻合，E_ALIGN 检查有实际对象。
4. **候选 8 例**：manifest 中仅 `c2_max_f32_tail24`（off=1952）、`c1_min_f16_tail`（off=208）有 ident，
   均 16B 对齐；其余 6 例 sum/mean 无 tail copy、不受限。
5. **本地测试**：`tools/mlvenv/bin/python tools/test_xmnpu_reduce_anyd.py --local-only` → **356/356 PASS**
   （15:00 复跑，1.89s；含 E_ALIGN 正负例/entry 一致性）。CLI 负例 `--R 1 --D 1 --kind max` 亦以
   `E_ALIGN` 退出 rc=1。结论：与 kc-elem 文档 §7.2 及实现一致，建议放行该本地约束；真机入册/gate
   仍待 kc-guard2（其余未决见 §7/§9.4）。

## 11. 真机 8 例结果与 rb2（R=600）FAIL 根因分析（2026-12-22 16:57–17:xx）

- lead 17:00 窗口放行（`m12659`）；先 preflight PASS + 设备健康检查（boot_id `26dedf3e-…`，Android 17，`su -c id` = uid=0 root/ksu），
  再单窗口 `test_xmnpu_reduce_anyd.py --device-run`。结果目录 `artifacts/xmnpu/p2reduce/device_results/`：
  `summary.json`（`version=reduce_anyd_device_results_v1`）、`device_before.json`/`device_after.json`（boot_id 同为
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a`，root 仍 ksu）、各例 `out_y_*.bin`/`runner_*.log`、`device_run.log`。
- **7/8 PASS**：`c1_sum_f32`、`c1_f16in_sum`、`c2_sum_f32`、`c2_sum_tail_outf16`、`c2_max_f32_tail24`、`c1_min_f16_tail`、
  `c2_mean_f16` 全部 `out_y[:len(expected)]` 逐字节一致（runner rc=0，~1.1ms instantiate / ~1.2ms launch）。
- **rb2_sum_f32（R=600,D=512,f32 sum→f32）FAIL**：out_sha `5eb0c580…` vs expected `15ea185c…`；实际 out 文件 4096B
  （=Rb*512*4），前 2400B 被修改、尾部 0x55；600 个 f32 值中 **413 个不等、187 个相等**；异常值分布：
  43,66,77,82,221,253,262,267,284,287,331,369,477,482,512,571 行等出现 ~1e34–1e37 级垃圾（如 `got[284]=-4.02e34`）。
  - 证据排除 copy2d：runner buffer init=pattern 下 x__c0 fnv64 `d8a63e33fc78fad6` == 预期 `copy(x)` 的 fnv64
    （runner 在 n0_copy2d 后 dump 的 x__c0 与 numpy 预期逐字节一致）；y 与 y__p0 fnv 相同 `67ac1e96f0e1d5c0`；
    n0/n2 为 stock `demo_add_f32_copy.elf`（DemoAddKernel，dispatch=600 与 2），结构同已验证的 R=8192 stock copy；
    n1 为 `tile_d9d265f3b7`（tile_reduce rows=600,D=512,f32 sum，旧 ELF `tile_69281184bb4f.elf`）。**故障定位在 n1 大 R
    reduce 内核**（本内核 7 例中只被 rb2 使用；R≤7 的 stage1 均 PASS）。
  - 离线分析：对 600×512 输入按 chunk 折叠（C=1，纯行内 512 列树）模拟，lane0 在零 padding 下 600/600 与 expected 一致；
    与各行唯一异常 lane 的 `self`/`prev` 值均不匹配；错误分布不是 flat window ±512 或 stride=600 移位、不是循环移位、
    也不是 512-chunk 置换；正确行 187 的集合不呈 module-k 规律；无 ISA 模拟器（notes 确认无 simulator）。
    最可能原因：**单 kernel rows=600 时多 block dispatch/重复读写的 a00←a20 复用、SYNC7+SYNC3 收尾/共享状态**在
    大网格下不成立/存在未建模的同步/窗口状态（旧 reduce notes 真机证据只有 R≤2：15 cases, rows∈{1,2}, 80 repeats）。
    结论按 lead 指示采用**保守行带切分**（每节点小 dispatch），不再用大 R reduce 单 kernel；是否进一步修模板/ISA
    归 kc-asm/kc-ir/guard2 后续判定。
- 设备运行脚本已知小瑕疵：`--device-run` 在失败时日志输出 7/8 PASS 但 CLI 退出码仍为 0（已查明 main 中
  `run_device_subset` 返回值 bug，后续顺手修，不影响结果判定）。

### 11.1 行带修复后真机复测：8/8 PASS（2026-12-22 18:37，lead 批准的一次窗口）

- 准备（18:23–18:36）：kc-guard2 task-101 完成——新 ELF `tile_1179fe1d8031.elf`（sha256
  `63c97285577acb46b827ffc2f7cd66e25f09cf77c083796797497a72467b670f`）精确入册 `REVIEWED_P1_ELF_SHA256`；
  旧 rb2 ELF `21a181ab…`/plan `d0090cf0…` 冻结入 `DEVICE_FAILED_*`；新规则 `TILE_REDUCE_MAX_DISPATCH=7`
  （tile_reduce 节点 dispatch>7 → NONWAIVABLE `PLAN_TILE_REDUCE_DISPATCH`）；guard 166/166、preflight 53/53、
  QA 26/26。本线复核（18:34）：`tools/xmnpu_preflight.py --allow-waiver --summary device_candidates` → **rc=0**
  （16 targets=8 plans+10 ELFs，unwaived=0，waived=1004；日志 `artifacts/xmnpu/p2reduce/preflight_banded_pass.log`）；
  `test_xmnpu_reduce_anyd.py` **406/406 PASS**（3.50s，`local_tests_final.log`）；candidates manifest 与当前 module
  sha 一致（`test_xmnpu_reduce_anyd.py`=`e8a88870…`，`xmnpu_reduce_anyd.py`=`9d25c569…`）。
- 真机窗口（18:37，单次不重试；脚本内置 preflight 门禁 + 每例 `timeout 30`（≤ lead 上限 60s，单例实测 ~1.1ms）
  + `flock -x` `.devlock`）：归档旧 16:57 失败结果至 `device_results_rb2_fail_20261222_1657/`；前/后健康检查
  `device_prehealth_banded.log`/`device_posthealth_banded.log`：boot_id 均 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`
  （未重启），`su -c id` uid=0 root/ksu，uptime 398792.83→398837.16s（连续）。
- **结果：8/8 PASS**（`device_results/summary.json`、`device_run_banded.log`，dev_rc=0）：

| case | expected B | out B | expected/prefix sha256 | 结果 |
|---|---|---|---|---|
| c1_sum_f32 | 4 | 4096 | `7c43239deb5f0edb…` | PASS |
| c1_f16in_sum | 16 | 4096 | `b3c9eca8102e59f6…` | PASS |
| c2_sum_f32 | 16 | 4096 | `7f45d62f95443624…` | PASS |
| c2_sum_tail_outf16 | 4 | 4096 | `1a31c0d506d715f4…` | PASS |
| c2_max_f32_tail24 | 16 | 4096 | `87dab9449535d8bd…` | PASS |
| c1_min_f16_tail | 12 | 4096 | `015ef683ff5689ff…` | PASS |
| c2_mean_f16 | 28 | 4096 | `904a61fb9524173b…` | PASS |
| rb2_sum_f32 | 2400 | 4096 | `15ea185cc3200537…`（命中预期） | PASS |

  - rb2：expected/prefix sha256 全值 `15ea185cc32005377a2a53154cabb06ae3812c276f58f7c2624ffd0b1b07063d`
    （2400B）；真机 out 全 4096B sha256 `3ebef0cc368ec587af14570ef3c323a21f8d84c715424723d49812b6d5baae8c`；
    runner log：dispatch 仅 stock DemoAddKernel 为 600/4/1，tile_reduce rows=4（`tile_f1f6acc849`）dispatch=4，
    共 452 节点；`midaGraphInstantiate -> 0 (43.319 ms)`（452 节点构图）、`LaunchGraphAsync=0 StreamSync=0
    DeviceSync=0 (8.158 ms)`；out `changed_vs_0x55=4087`（2400B 有效前缀 + final 写满 4096B），尾部非有效区
    不影响 prefix 对拍。
  - 7 例小图：instantiate 0.568–1.372ms、launch+sync 1.035–1.477ms（c2_sum_f32 1.477ms 最大）。
- 独立三方对拍（`device_results/verify.json`，`all_ok=true`）：对每例用 manifest 的 (R,D,dtype,kind,out_dtype,seed)
  重算 `run_local`（GC.compile_graph→GC.interpret）并与 numpy 参考、`expected.bin`、真机 `out_y.bin[:len(expected)]`
  逐字节比较，8/8 全等（`gc_interpret_vs_ref=true`、`interpret_eq_ref_eq_device=true`），且 plan sha 与 manifest 一致。
- 结论：行带切分修复 rb2 大 R FAIL（R=600 sum f32 2400B bit-exact）；旧大 R 单 reduce 内核路径已冻结，新 plan 由
  `TILE_REDUCE_MAX_DISPATCH=7` 守卫；R≤7 legacy 路径 ELF/plan 不变。

## 12. 行带安全切分（R>7；2026-12-22 17:35–18:05，lead m12868 指示）

**实现（`tools/xmnpu_reduce_anyd.py`，不改 TileIR/GC/guard）**：
- 常量：`MAX_R_PER_NODE = 7`（实证安全上限：7/8 真机 PASS 案例最大 R=7）、`BAND_ROWS = 4`（≤7；使 f32 partial 槽
  偏移 `g*4*4=16g` 字节与 f16 输入 band 别名 `g*4*512*2=4096g` 字节均 16B 对齐）。验证字段新增 `banded`、
  `num_bands`、`band_rows`、`max_r_per_node`、`stage1_rows_per_node`、`combine_final_rows`、
  `combine_final_row_fallback`、`stock_copy_dispatch`、`num_plan_nodes`（`num_nodes` 仍为 IR 节点数；Rb>7 时
  combine/final 走 `row_fallback=True` 展开为 Rb 个单行节点，plan 节点数多 `C*(Rb-1)`）。
- **R≤7 完全不变**（legacy 路径/节点/ELF/plan sha 不变；8 例中 7 例保持原 ELF）。
- **R>7 行带 lowering**（`make_ir`）：每 chunk 1 个 stock copy2d `X→x__c{c}`（rows=R，未改 stock DemoAddKernel；
  实测 n0 搬运 100% 正确）；对每个 band g（r0=g*4，rg=min(4,R-r0)，nb=ceil(R/4)）：
  1) 从 x__c{c} copy2d 提取 `x__b{g}_c{c}`（rows=rg, copy=w, stride 512；源别名 `r0*512*ea` 对齐）；
     有 ident 时 fill `y__b{g}_ident`（rows=rg,width=tail）+ tail copy 到 `x__b{g}_c{C-1}` 的 dst_off=w_last；
  2) 每 chunk reduce `tile_reduce(rows=rg, stride_a=512, stride_c=1, in_dtype=dt→f32)` → `y__b{g}_p{c}`；
  3) copy2d 把 `y__b{g}_p{c}`（f32，rg 元素）拼到 `y__p{c}` 的 dst_off=r0（`r0*4=16g` 对齐；`y__p{c}` 以
     `out_bytes=Rb*512*4`、init=zero 建立，尾部自然为 0；copy2d 自动生成受控 dst 别名）。
  最后 combine(C-1 个平衡点加/最大/最小，rows=Rb，width=512，f32) + final(rows=Rb，mul(1/D) 或 cast，out_dtype)。
  Rb>7 时 combine/final 节点加 `row_fallback: True`（GC 展开单行节点 dispatch=1）。
- **安全性**：所有生成内核（tile_reduce/tile_pointwise）每节点 rows≤4（≤7）→ dispatch≤4/1；仅 stock
  `DemoAddKernel` 块拷贝 nodes 保留大 dispatch（n0 R、band 提取 rg≤4、拼接 copy1）；所有 `subbuf` 偏移 `%16==0`。
  尾部零/恒等元语义与 §7.3 相同；E_ALIGN 仍默认强制。
- **规模**：R=600,D=512 sum：nb=150，IR 452 节点/plan 452 节点/298 subbuf，plan 169012B；plan 解析与 GC compile
  约 0.2–0.4s；本地仿真 ~0.06s。R=4096,D=16：nb=1024，IR 3074 / plan 3081 节点（row_fallback 展开 final 8 节点），
  subbuf 2060 全对齐（plan ~1.1MB，本地通过）。R=600,D=1000 mean f32→f16：904 节点。
- **测试**：新增 `test_banding()`（已接入 main）：R=7 legacy vs R=8 banded 边界；8 个 banded case
  （R8_sum、R17_min_f16_tail、R17_max_tail24、R600_sum、R600_mean_tail_outf16、R600_stride(311)、R8_mean_c2_f16、
  R4096_rowfallback）本地 bit-exact（对 numpy/f32 逐级树参考），逐例断言节点数、plan 节点数、`dispatch≤7`
  （仅 stock DemoAddKernel 允许大 dispatch 且数量=C）、subbuf off%16==0、row_fallback 展开数、R600 的 452 节点/298 别名/
  y__p0 zero 4096B。全套：**406/406 PASS（3.9s）**。仓库 QA 26/26 待本轮末复跑（见 §13）。
- **约束/限制（写入清单）**：
  - 大 R 时 plan 节点/大小线性增长（每 band 3C 节点；R=600,C=1 → 452 节点/169KB；R=4096 → 3081 节点/~1MB）；
    极端 R=65535 × C=128 会产生 ~数十万节点，不适合作为生产；生产路径仍应等 kc-ir task-90 的 loop/TMA 后端。
  - band 提取/拼接依赖 stock copy2d 的大量 small-index 节点；TMA u16 限制仍同 §4（R>1 时 stride_a≤65535）。
  - E_ALIGN 对 tail copy 的保守约束仍适用（R>7 行带后同样）；partial 拼接用元素偏移 `r0`（f32）故 16B
    对齐自动成立；若后续改 BAND_ROWS 或输出 dtype 需重新核对对齐。
  - 未改 `tools/xmnpu_tileir*.py`、GC、guard；只改 `tools/xmnpu_reduce_anyd.py`、`tools/test_xmnpu_reduce_anyd.py`、
    本笔记与重生成 `artifacts/xmnpu/p2reduce/device_candidates/`。

## 13. 复测候选与待办（2026-12-22 18:06，本地，未触设备）

- 重 emit 已清理旧候选（`clean_generated_dir` 仅删除本工具生成文件：`tile_*.elf/recipe.json`、`*.xkg`、`*.in.bin`、
  `*.expected.bin`、`*.meta.json`、`manifest.json`）；`artifacts/xmnpu/p2reduce/device_candidates/` 49 文件，manifest：
  `counts={cases:8, unique_elfs:8, unique_kernels:15}`；rb2：`tile_1179fe1d8031.elf`（sha256 `63c97285577acb46…`，
  4568B，2 kernels `tile_b9deadd777`+`tile_f1f6acc849`），plan `899e2b8ef783b1c4…`（169012B，452 节点，298 subbuf），
  banded=True, num_bands=150, band_rows=4, combine_final_rows=2, stage1_rows_per_node=4, stock_copy_dispatch=600。
  其余 7 ELF 与旧候选逐字节相同（sha 见 §9.3）。
- **preflight 现状（18:05）**：8 plan 中 7 个 PASS；`rb2_sum_f32.xkg` FAIL（errors=4）；ELF 10 个中 9 PASS，
  **唯一新 ELF `tile_1179fe1d8031.elf` FAIL（errors=13）**：`TEMPLATE_BODY`×1、`TEMPLATE_SYNC`×1（对 kernel
  `tile_f1f6acc849` 的 reduce body 套用 TileIR v1 pointwise 结构检查；**与旧已入册 reduce ELF 的失败原因完全相同**），
  `ISA_CTRL_UNVERIFIED`×4、`ISA_SYNC_UNVERIFIED`×45（policy 级，旧入册 ELF 同类走 waiver）。其中
  `tile_f1f6acc849` 文本已在已入册 `tile_63ea5a9f2029.elf`（c2_sum_f32）中；`tile_b9deadd777` 文本已在旧 rb2
  入册 ELF（`tile_69281184bb4f.elf`）中。已向 kc-guard2 请求按精确 SHA 将新 ELF `63c97285577acb46…` 入册
  （并建议对 `tile_69281184bb4f.elf` 旧 rb2 大型 reduce ELF 做 fail-closed 处置：移除/拒绝 rows>7 的 reduce 内核计划，
  防止绕过行带直接生成旧式大 R plan）。
- **logs（已落盘，18:11–18:12）**：`artifacts/xmnpu/p2reduce/local_tests.log`（406/406）、`emit_banded.log`、
  `preflight_banded.log`（18:11，仅新 ELF+rb2 plan FAIL）、`qa_after_band.log`（仓库 QA 26/26 PASS，40.2s）。
- **待办（需 lead 窗口 + kc-guard2 新 ELF 入册）**：复跑 8 例（含 rb2 行带版）真机；预期 rb2 改为 452 节点/150 band
  小 dispatch 后 PASS；验证后更新本笔记、关闭 task-97。**在 lead 明确批准前不触设备**。

### 13.1 完成状态（2026-12-22 18:40）

- kc-guard2 task-101 完成（新 ELF 入册 + 旧 rb2 冻结 + `TILE_REDUCE_MAX_DISPATCH=7` 规则 + guard 166/166、
  preflight 53/53、QA 26/26、preflight PASS；详见 `notes/xmnpu-guard.md` §9.41）。
- 本线复核：preflight rc=0（`preflight_banded_pass.log`，unwaived=0, waived=1004）；本地 406/406（`local_tests_final.log`）。
- lead 18:34 批准一次 8 例复测窗口 → 18:37 真机 **8/8 PASS**（§11.1；`device_results/`，旧失败结果已归档
  `device_results_rb2_fail_20261222_1657/`）；前/后健康检查 boot_id 同为 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、
  root/ksu 正常、uptime 连续。无异常、未重试、未再触设备。
- verify.json：8/8 `GC.interpret == numpy ref == expected.bin == device out prefix`，plan sha 与 manifest 一致。
- task-97 标 completed。遗留：极端大 R（如 R=65535×C=128）行带 plan 节点数过大，不宜作为生产路径；生产 reduce
  仍应等待 kc-ir task-90 loop/TMA 后端；`--template-policy` 的 reduce 结构模板缺口仍 fail-closed（kc-guard2 保持，
  不放宽）。行带与 guard 规则（`TILE_REDUCE_MAX_DISPATCH=7`）文档已同步。

## 14. 2026-12-24 lead 口径复核（无设备操作）

- 当前结论：`reduce_anyd_v1` 行带化后 **8/8 真机 PASS**（2026-12-22 18:37；`artifacts/xmnpu/p2reduce/device_results/`，前/后健康检查 boot_id `26dedf3e…` 未变），本地 `--local-only` **406/406**；是已关闭的 P2 里程碑，不再是“待 guard/窗口”的候选。
- 边界不变：图级组合 helper（512-lane 分块/平衡树；`R>7` 行带，`MAX_R_PER_NODE=7`/`BAND_ROWS=4`），受 TMA u16 行跨度（`R>1` 时 `stride_a≤65535`，否则 `E_STRIDE_U16`）与 tail copy 16B 对齐（`E_ALIGN`）约束；不证明任意轴/ONNX 自动 Reduce、TMA 计数循环、GEMM 或 Gate M2；旧 rb2 大 R ELF 仍 fail-closed。
- 验收/状态校准：`notes/xmnpu-v1-acceptance.md` 顶部当前口径与相关陈旧条目已加 12-24 注记，guard 记录 §9.40/§9.41，工具链状态 §68。
