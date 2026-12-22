# xmnpu P2 每行独立单 pass 回退（row-fallback）—— 真机验证与 GC 集成设计

> 日期：2026-12-22 09:56（Asia/Shanghai）｜owner：kc-elem（task-75，阶段 3c）
> 写范围：`notes/xmnpu-p2-rowfallback.md`、`notes/xmnpu-p2-probes.md`、`tools/xmnpu_p2_rowfallback.py`、
> `tools/test_xmnpu_p2_probes.py`、`artifacts/xmnpu/p2probes/*`。
> 状态：**真机 PASS（两组合、严格单次）**；生产共享文件（GC/编译器）未改。GC 集成需 lead/kc-ir 协调后小 hunk 落地。

## 1. 结论（TL;DR）

- 单核多 pass（`P-L1-pack` v1 与 `multi_tma_pass_v2`）在真机均 FAIL 且输出逐字节相同（pass1 不生效），
  已冻结停用（`kernel` 侧 `PLAN_PL1_DEVICE_FAILED` / guard fail-closed）。
- 回退方案 **row-fallback**：**每行 1 个独立的已验证单 pass `tile_pointwise` v1 节点**（`rows=1,width=256,f32→f32`），
  通过共享父缓冲 + 行 `subbuf` 别名 + 串行 `edge` 链处理多行；不造新模板、不造新指令、不依赖多 pass/中段 sync。
- **2026-12-22 09:51/09:53 真机单次各 1 次：scalar 与 rowparam 组合均 1024/1024 f32 逐字节匹配 expected**
  （4096 B sha256 `5dd41c78bd0b3d8750047faad8930964ab0a6ba6480002a67006c10c57f14dd8`），
  `StreamSync=0 DeviceSync=0`、`LaunchGraphAsync=0`，前后健康（root uid=0、boot_id 不变、无重启）。
- 两个 ELF 已由 kc-guard2 复核入册精确 SHA 契约：
  - scalar：`tileir_pointwise_v1`（精确 SHA `d3568187…114c`）；
  - rowparam：新契约 `tileir_pointwise_v1_rowparam`（精确 SHA `c25b43fb…cac9`，仅此 ELF 形态）；
  - preflight `--allow-waiver --template-policy --summary`：`targets=4 (plans=2 elfs=2) unwaived_errors=0
    unwaived_warnings=0 waived=48 missing=0`（输出存 `artifacts/xmnpu/p2probes/row_fallback_preflight.txt`）。
- 推荐定位：**P2 lowering/多行后端的安全默认回退路径**（per-row 节点 + subbuf 别名），直到
  TMA-in-loop / multi-row 模板（`tma_loop_v1` 等，待 `d00` 计数循环与 TMA 循环语义表）真机验证后再替换。

## 2. 真机证据（单次，lead 09:52 窗口批准；无重试）

### 2.1 scalar（09:51，adb 端 0.12 s）

| 项 | 值 |
|---|---|
| plan | `artifacts/xmnpu/p2probes/pl1_row_scalar.xkg`（1512 B，sha256 `7aaf2bc9bf69d70cc9743ac32821b6d56a29e2ed04844cadd36aa856b812379d`） |
| ELF | `artifacts/xmnpu/p2probes/row_affine_f32_w256.elf`（2480 B，sha256 `d356818794d4d176921dab6b953a794fae00ea3f86348543040986c5e927114c`，72 words，kernel `tile_7c787be4d3`） |
| 输入 | `pl1_desc_pack.input.bin`（4096 B，sha256 `e4a2e576…72615`） |
| 期望 | `pl1_desc_pack.expected.bin`（4096 B，sha256 `5dd41c78…4dd8`） |
| 输出 | `device_rf_scalar_out.bin`（4096 B，sha256 `5dd41c78…4dd8`，**MATCH=True，f32 mismatches=0/1024**） |
| 运行 | `midaModuleLoadData=0`；`GetFunction(...:tile_7c787be4d3)=0`；`midaGraphInstantiate=0 (0.788 ms)`；`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (1.089 ms)`；`nodes=4 edges=3 bufs=8`；`plan args=6 dispatch=1,1,1 block=512,1,1 shared=131072 il=1 tr=0` |
| 健康 | before `boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a root=0 uptime=367283.43` → after `same boot_id root=0 uptime=367283.79`（无重启） |
| 日志/产物 | `device_rf_scalar.log`（sha256 `e6864572335a1c159834367078922a04d28bbcb330b0e5ea4578a140c802b540`）、`device_rf_scalar_out.bin` |

节点/参数：4 节点 `row0..row3` 同 ELF；父缓冲 `x`/`y`（4096 B zero），行别名
`subbuf x__r{r} x r*1024 1024`、`subbuf y__r{r} y r*1024 1024`；每节点 3 个 TMA 描述符：
`arg=tma:x:3:0:256,1,1:256,1,1,1:256,1,1,1`、`arg=tma:x:3:1:256,1,1:256,1,1,1:256,1,1,1`（b 用同一行 x）、
`arg=tma:y:3:2:256,1,1:256,1,1,1:256,1,1,1`，加 3 个 u32 槽：偶数行 `arg=u32:1069547520 arg=u32:3196059648 arg=u32:0`
（p6=1.5f/p7=-0.25f），奇数行两值互换；`edge row0 row1 → row1 row2 → row2 row3`。

### 2.2 rowparam（09:53，adb 端 0.13 s）

| 项 | 值 |
|---|---|
| plan | `artifacts/xmnpu/p2probes/pl1_row_param.xkg`（1521 B，sha256 `f853111947ca9d935269d43f34661306d947420d4463187e322aa488092c6f95`） |
| ELF | `artifacts/xmnpu/p2probes/row_param_affine_f32_w256.elf`（2352 B，sha256 `c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9`，64 words，kernel `tile_7148b066d6`） |
| p 缓冲 | `pl1_row_param.p.bin`（32 B，sha256 `f2341617b871af07b5e9529a60b449a7adfc1a3c11271145359c6aed16cafd5e`；4 行 × [p6,p7]/[p7,p6]） |
| 输出 | `device_rf_rowparam_out.bin`（4096 B，sha256 `5dd41c78…4dd8`，**MATCH=True，mismatches=0/1024**） |
| 运行 | `GetFunction(...:tile_7148b066d6)=0`；`midaGraphInstantiate=0 (0.681 ms)`；`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (1.248 ms)`；`nodes=4 edges=3 bufs=12`；`args=6 block=512,1,1 shared=131072` |
| 健康 | before `boot_id=26dedf3e…01a root=0 uptime=367402.42` → after `same boot_id root=0 uptime=367402.82`（无重启） |
| 日志/产物 | `device_rf_rowparam.log`（sha256 `13c1f8f559a8ce594a52046527c4a85b6fe4a5f1f9b15509edf8099a665fd303`）、`device_rf_rowparam_out.bin` |

节点/参数：4 节点 `row0..row3` 同 ELF；`x`/`y`/`p` 父缓冲，行别名 `x__r1..3`/`y__r1..3`/`p__r1..3`
（`subbuf p__r{r} p r*8 8`）；每节点描述符：
`arg=tma:x:3:0:256,1,1:256,1,1,1:256,1,1,1`、`arg=tma:p:3:1:2,1,1:2,1,1,1:2,1,1,1`（或 `p__r{r}`）、
`arg=tma:y:3:2:256,1,1:256,1,1,1:256,1,1,1`，u32 槽全 0；串行 edges。`expr = a*rowparam(0)+rowparam(1)`，kW=2。

### 2.3 复现（仅记录；真机需 lead 窗口 + guard 契约）

```bash
# 本地
tools/mlvenv/bin/python tools/xmnpu_p2_rowfallback.py --selftest
tools/mlvenv/bin/python tools/test_xmnpu_p2_probes.py            # 147/147（含设备结果/manifest 断言）
tools/mlvenv/bin/python tools/xmnpu_preflight.py \
  artifacts/xmnpu/p2probes/pl1_row_scalar.xkg artifacts/xmnpu/p2probes/pl1_row_param.xkg \
  artifacts/xmnpu/p2probes/row_affine_f32_w256.elf artifacts/xmnpu/p2probes/row_param_affine_f32_w256.elf \
  --allow-waiver --template-policy --summary
# 真机（单次，持锁 + timeout 15s；harness 在 /tmp/kc_elem_work/p2_row_scalar_run.py，
#   p2_row_rowparam_run.py，未入生产库；命令串：
#   su -c "{ flock -x 0; cd /data/local/tmp/fsr4_npu/p2probe_rf && \
#     LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 \
#     timeout 15 /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run \
#       --plan pl1_row_scalar.xkg --elf-dir . \
#       --in-file x:pl1_desc_pack.input.bin --out-file y:out.bin; } 0< /data/local/tmp/fsr4_npu/.devlock"
#   rowparam 另加 --in-file p:pl1_row_param.p.bin）
```

## 3. 为何选 per-row 单 pass（而不是继续调多 pass）

- 真机事实：单核多 pass 的 v1/v2 输出完全相同（pass1 不生效，所有行 = pass0 的 `f0(x)`），
  而 stock 语料 2521/2521 个 `sync7`/`sync3` 收尾都紧接 `d4c/06`，多段 stock 只在最终段尾放一次；
  `d4c/06` / `sync7+sync3` 的确切语义尚无静态证明（kc-asm 未回语义表），继续多 pass 实验风险高。
- per-row 单 pass 直接复用已验证的 v1 单 pass 模板/rowparam `T=9` 模板、现有 `subbuf` 别名与
  `plan`/GC/guard 协议；**无需任何新模板/新 ISA**（scalar 命中既有 `tileir_pointwise_v1` 精确 SHA 白名单；
  rowparam 命中 kc-guard2 新契约 `tileir_pointwise_v1_rowparam`）。
- 已知代价：每行一个节点（节点数=rows），行间串行 edge 损失行间并行；适合中小行数（或作为长行
  width>512 列向 tile + 行回退组合）；待 TMA-loop/多行模板到位后可替换。

## 4. GC 集成设计（最小 hunk，未直接改共享文件；供 lead/kc-ir 评审）

目标：在 GC 的 TILE 分支把 `tile_pointwise`（v1）带 `rows>1` 的节点展开成 per-row 节点（row-fallback），
输出 plan 与上面真机验证的 `pl1_row_scalar.xkg` / `pl1_row_param.xkg` 形态**逐字节同构**；
默认行为不变（`rows==1` 或现有单节点路径完全不变）。

1) **节点数据（lowering → GC）**：现有 `tile_pointwise` 节点 `cfg={kind:"tile_pointwise", rows:R, width:W, ...}`；
   当 `rows>1` 且 v1/单 pass 且 `W<=512`（若 W>512 先按既有多 tile/列切分，再对每列 tile 做行回退，或先拒绝）
   时启用 row-fallback。`a/b/out` 为形状 `[R,W]` 的父缓冲；`p`（rowparam）为 `[R,kW]` f32。
2) **展开**：GC 内部对 `r in 0..R-1` 生成节点 `nid__r{r}`（或沿用 `nid` + `#r`；需保证 node id 唯一且 plan 行格式合法）：
   - `TO.node_node(nd_r, nid_r, tile_elf)` 的输入改写成 per-row 视图：`rows=1, width=W, stride=W*elem`；
     `a_name/b_name/out_name` 为 `x`（r=0）或 `x__r{r}`（r>0），rowparam `p_name` 为 `p`/`p__r{r}`；
   - 在 GC `add_buf` 父缓冲后，对 r=1..R-1 调 `add_alias("x__r%d"%r, base_x, r*W*elem, W*elem)`
     （同理 `y__r{r}`；rowparam 加 `p__r{r}` off=r*kW*4 size=kW*4）；alias 名需全局唯一（可用 `sub_name` 规则）；
   - 每节点 3 TMA 描述符与 scalar/rowparam 参数、`args=6`、`block=512,1,1 dispatch=1,1,1 traversal=0 shared=0x20000`
     完全复用 `TO.node_node` 现有输出；
   - `edge`：父缓冲 producer→row0，row{r}→row{r+1}（串行；已验证）；`producers[out]` 指向最后一行节点；
     `interpret` 分支：GC 解释时可按 `TO.node_ref` 对每行（或对整 rows 节点用 `TO.node_ref` 直接求值一次，
     须保证与设备/plan 一致；建议复用 `xmnpu_p2_rowfallback.interpret` 的逐行逻辑或 `TO.node_ref` 切行）。
3) **ELF 复用/白名单**：per-row 节点共享同一 ELF（v1 单行 width=W 的 recipe 决定 ELF），不产生新 ELF；
   但**新宽度/新 expr/新 rowparam 配方**会产生新 ELF，仍须按现政策交 kc-guard2 复核入册精确 SHA
   （scalar 走 `tileir_pointwise_v1`；rowparam 走 `tileir_pointwise_v1_rowparam` 形态规则或新 SHA 注册）。
   若修改任何寄存器分配/参数形态，现存精确 SHA 契约即失效，必须重新提交。
4) **限制与守卫**：`rows>1` 的 row-fallback 仅接受 `rows>=2, width<=512, elem∈{f16,f32,u8,i8}`（按现有 v1 能力）、
   输入/输出至少 4B 对齐、缓冲尺寸 `>= rows*width*elem`；`rows` 过大（节点数/plan 体积、runner instantiate
   上限 ~7081 节点）应显式报错或由上层分块，不得静默截断；`--emit-elf` 仍只发射一次 ELF；`plan` 文本注释保留
   row-fallback 元信息（如 `# row-fallback rows=R width=W`）便于 debug；默认 `rows==1` 的 plan 文本不得改变（sha 稳定）。
5) **接口给 kc-ir tilegen**：`TileBackend` 的多行后端可选择 per-row 展开（同一 `TileProgram` 生成
   per-row 节点 + `x__rN/y__rN/p__rN` 别名，交由上面 GC tile 分支实现）；默认 `tile_backend=None`/`rows==1`
   行为逐字节不变，需显式开关。固定字段与本文件 §2 一致（`args=6`、`block=512,1,1`、`dispatch=1,1,1`、
   `shared=0x20000`、`traversal=0`；T=9 行参 TMA：gid=1，P1=`(kW,1,1)`、P2=`(kW,1,1,1)`、P3=`(kW,1,1,1)`）。
6) **建议落点（最小修改）**：
   - `tools/xmnpu_tileir_ops.py`：给 `node_node(nd, nid, tile_elf)` 增加可选 `row=0/rows=None` 或
     `row_view={"a_name":...,"b_name":...,"p_name":...,"out_name":...}`，默认 `None` 保持现行为逐字节一致；
     或新增 `node_rows(nd, nid, tile_elf)` 返回逐行节点+别名清单（`node_nodes` 现有宽行切分保持不动）；
   - `tools/xmnpu_graph_compiler.py` TILE 分支：按 `row_fallback` 展开（需与 lead/kc-ir 协调，改前读最新文件中
     TILE 分支与 `add_alias`/`interpret` 路径；此前 v2c 宽行 hunk 曾由我落盘并保留在 GC，勿覆盖他人修改）。
   - 本次未改共享文件；等 lead/kc-ir 同意后落地并跑 `test_xmnpu_tileir_ops.py` / `test_xmnpu_p2_probes.py` / QA 26/26。

## 5. 未决/限制

- row-fallback 目前仅有 `rows=4,width=256,f32→f32` 两个 recipe 真机证据（scalar u32 槽、rowparam kW=2）；
  其他宽度/行数/dtype/表达式会生成不同 ELF，需按 guard 精确 SHA 契约逐个复核后才可真机（或等通用模板放松）。
- rowparam 新契约 `tileir_pointwise_v1_rowparam` 仅接受当前精确 SHA `c25b43fb…cac9` 与当前发射形态
  （offsets uses_a=True/uses_b=False、ea=ec=4、in_b4=out_b4=0；T=8 tensor load + T=9 参数组
  `movi_v(9,0x2000|0x2004)`→`a00 f32 T=9 load`→`sync4`→紧随 f32 vec602 消费该 reg 等；见 notes/xmnpu-guard.md §9.32）。
- 多 pass / 宽行（W>512 多 TMA pass）路线冻结；`d4c/06` 语义与多段执行仍未解（kc-asm 待回）。
- 真机 harness 仅在 `/tmp/kc_elem_work/`（未入生产）；生产 `xmnpu_p2_probes.py --device` 仍默认拒绝访问设备。
- 设备当前健康（09:53 后无操作）；lead 已收结果，kc-model/kc-ir 已同步。

## 6. GC 集成落地（2026-12-22 10:25–10:49，lead 10:07 批准 + kc-ir 10:22 确认）

**结论**：`row_fallback` 显式 opt-in 已落 `tileir_ops` + GC TILE 分支最小 hunk；
默认路径（无字段，含 rows>1 单节点/宽行列 tile）逐字节不变（15 冻结模型 plan sha+bytes 全部一致）；
本地全部回归通过；未触设备、未改 guard/v2 冻结文件/kc-asm int8 hunk。

**文件与 diff 摘要**
- `tools/xmnpu_tileir_ops.py`（mtime 10:26:14，29936 B）：
  - 新增 `ROW_FALLBACK_MAX_ROWS=512`、`_row_fallback_requested(nd)`、`_row_view_nd(nd)`、`_elf_func(nd)`；
  - `collect_funcs` 用 `_elf_func(nd)`（row_fallback 节点按单行视图 `rows=1,width=W,stride_*=W` 进 ELF/kernel 名）；
  - `node_nodes`/`node_node` 对 `row_fallback` 节点抛 `TileOpError("...use node_rows()")`；
  - 新增 `node_rows(nd,nid,tile_elf)`：无字段时等价 `node_nodes`；`row_fallback: True` 且
    `rows=R∈[2,512]、width∈[1,512]、紧凑行(stride_*=width 元素)` 时展开 R 个节点
    `%s__r{r}`（r=0 用父缓冲；r>=1 建 `%s__r{r}_a/_b/_p/_c` 别名 4 元组 `(alias,parent,off_bytes,size_bytes)`，
    a/b off=r*W*ea、size=W*ea；p off=r*kW*4、size=kW*4；c off=r*W*ec、size=W*ec）；
    TMA `P1=(st,1,1) P2=(st,1,1,1) P3=(box,1,1,1)`（rowparam desc1=(p,kw,fmt3,box=kw)）；
    args 3 TMA + u32 slot6/7/0；extra `block=512 dispatch=1 traversal=0 shared=0x20000`；
    `cfg=orig_cfg`（父缓冲完整 bytes）、`row_cfg=单行 cfg`、`length=orig_cfg[buf_bytes_c]`、`R=1,W=W,f=row_view`、
    `in_names` 仅 r=0 列父输入、`row`/`row_count`/`a_arg`/`b_arg`/`p_arg`/`out_arg` 供调试；
  - 合法输入须显式 `rows`（缺省报错）、`n` 若给须 `==rows*width`；`row_tiles`、`row_params`（预留）、
    reduce/非 tile_pointwise、width>512、stride!=width 均显式报错。
- `tools/xmnpu_graph_compiler.py`（mtime 10:26:37，90411 B；含 kc-asm 10:21 int8 hunk 3 处未覆盖）：
  - TILE 分支 `tns = TO.node_nodes(...)` → `tns = TO.node_rows(...)`（+1 行注释）；
  - aliases 循环支持 4 元组：`an,par,off = al[0],al[1],al[2]; asz = al[3] if len(al)>3 else bufs[par]["size"]-off; add_alias(an,par,off,asz)`
    （旧列向 3 元组尺寸语义不变；行回退别名显式单行 size）；
  - 其余（add_buf 父缓冲一次、producer→r0、r→r+1 串行边、producers[out]=最后一行、interpret 原 rows=R 节点）
    沿用既有 TILE 分支逻辑，未新增 GC interpret 代码。
- `tools/test_xmnpu_tileir_rowfallback.py`（新增，27722 B? 见文件）：15 项本地 selftest。

**本地验证（10:35–10:47）**
- `tools/mlvenv/bin/python tools/test_xmnpu_tileir_rowfallback.py` → **15/15 PASS**：
  默认 rows=4 scalar/rowparam 单节点+plan/ELF 指纹冻结、默认 rows=1、`node_rows==node_nodes`（含宽行列 tile）、
  row_fallback scalar/rowparam/f16→u8/binary(a,b)/kW=1、多节点 ELF 去重+宽行列 tile 保留、显式 opt-in、
  负例（rows=1、缺 rows、rows>512、width>512/0、stride_a/c、n mismatch、row_tiles、row_params、非 pointwise、
  node_nodes/node_node 拒绝、GC 编译拒绝）。
- `test_xmnpu_tileir.py` PASS；`test_xmnpu_tileir_reduce.py` PASS（15 cases）；`test_xmnpu_tileir_ops.py --local-only` **51/51**；
  `test_xmnpu_p2_probes.py` **147 PASS / 0 FAIL**；`test_xmnpu_tilegen.py` **190 PASS**；
  `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（48.1 s）。
- 冻结 15 模型 dry-run 重编译（`--dry-run`，按 PLAN_REGISTRY tile_backend；不含真机）：
  15/15 plan sha256 与 bytes 与 `models/reports/p4_device_20261222_100852.json` **完全一致**
  （含 densenet121/ googlenet tileir 858/181 个 tile_pointwise 节点；candy/mosaic 等 off 模型均一致）。
- 新增指纹：默认 rows=4 scalar ELF `tile_a268a0f1ac25.elf` sha `850c3700…533e`，plan `61b75168…e0f7`；
  默认 rows=4 rowparam ELF `tile_b32fe94487d1.elf` sha `6d676a94…d60e`，plan `a3ea39ab…c644`；
  row_fallback scalar 共享 row-view ELF `tile_7c787be4d3bf.elf` sha `9028b0fa…83e7`（与 rows=1 同 recipe 同字节），plan `7d992626…726b`；
  row_fallback rowparam ELF `tile_7148b066d648.elf` sha `c87ec569…51e9`，plan `84d8f049…db30`；
  row_fallback f16→u8 ELF `tile_fc6903def60a.elf` sha `170d58ef…11b8`，plan `c4757c35…82de`。

**给 guard/真机的注意**
- GC 默认 ELF 模块名/封装与 `xmnpu_p2_rowfallback.py`（`MODULE_NAME="row_fallback_p2.mida"`）不同：
  - scalar row-view ELF GC 字节 sha `9028b0fa…`（2472 B）vs 已入册 `row_affine_f32_w256.elf` sha `d3568187…`（2480 B）；
  - rowparam row-view ELF GC 字节 sha `c87ec569…`（2344 B）vs 已入册 `row_param_affine_f32_w256.elf` sha `c25b43fb…`（2352 B）。
  kernel 名相同（`tile_7c787be4d3` / `tile_7148b066d6`）；字节差在 ELF 模块/封装元数据（差 8 B）。
  若后续用 **GC 生成的 plan/ELF** 做真机 row_fallback 测试，需把这两个新 SHA 交 kc-guard2 复核入册/模板匹配
  （或改用已验证的 rowfallback.py 产物；生产 GC 不特判模块名）。
- 真机 row recipe 未申请（等 lead 窗口）；设备自 09:53 后未操作。

### §6.1 行别名的 subbuf 基址对齐说明（回应 kc-ir 复核 caveat，10:53）
- GC 展开 `row_fallback` 的行别名基址与 `xmnpu_p2_rowfallback.py` 真机 PASS 用例同类：
  `pl1_row_param.xkg`（09:53 真机 PASS，1024/1024 bit-exact，out sha `5dd41c78…4dd8`，见 §2.2/§3）
  的实际 plan 行为：
  - `subbuf x__r1 x 1024 1024`、`x__r2 x 2048 1024`、`x__r3 x 3072 1024`（y 同）；
  - `subbuf p__r1 p 8 8`、`p__r2 p 16 8`、`p__r3 p 24 8` —— **p 别名基址 8/16/24 B，非 16B 对齐**；
  - 每行节点 `arg=tma:p__rN:3:1:2,1,1:2,1,1,1:2,1,1,1`（desc1 fmt=3、kW=2、box=2）并 `block=512 dispatch=1`。
- 结论（经验证据，非全称证明）：**8B 步长的 f32 行参 TMA 描述符基址（8/16/24B）在真机可用**（该 recipe/shape 下 0 mismatch）；
  因此不对 `(kw*4)%16==0` 做编译期硬拒（否则会拒绝已验证的 kW=2 rowparam 行回退用例）。
- 仍**未真机验证**的组合：`a/b/c` 行偏移非 16B 对齐（如小 W 使 `W*ea`/`W*ec` 非 16 倍数，W=7 f32=28B）、
  kW>2 或 kW=1（4B 步长 p 别名）、更多/更少行数、其他 dtype 的 p 行参。这些组合上机前需单独最小探针/guard 复核；
  `row_fallback` 的 device 证据仅覆盖 scalar/rowparam W=256 rows=4（及 f32/s8? 仅本地）。
- 如未来收窄/放宽规则，建议由 kc-guard2 依据新真机证据决定，避免把未验证组合当成已验证。

### §6.2 a/c 别名 16B 对齐校验（10:59 按 lead/kc-ir caveat 增加）
- `tools/xmnpu_tileir_ops.py::_row_view_nd` 新增编译期校验（所有入口 collect_funcs/node_rows/interpret/compile 均走）：
  - `uses_a/uses_b` 且 `(W * row_cfg["ea"]) % 16 != 0` → `TileOpError("E_ROW_ALIGN row_fallback ...: input row-alias offset X bytes (width=W * in_elem=E) is not 16B aligned")`；
  - `(W * row_cfg["ec"]) % 16 != 0` → `TileOpError("E_ROW_ALIGN ... output row-alias offset ...")`；
  - p 行参别名（`r*kW*4`）**不**硬拒（已有 pl1_row_param 8/16/24B 真机 PASS 证据，见 §6.1）。
- 影响：合法行回退 W 须使输入/输出单行字节数为 16 倍数（f32 W 为 4 倍数；f16 输入 W 为 8 倍数；u8 输出 W 为 16 倍数）；现有本地/真机用例（W=256 f32、W=128 f16→u8、W=64、kW=1/2）全部合法，默认无 `row_fallback` 路径与宽行列 tile 路径不受影响。
- 测试：`tools/test_xmnpu_tileir_rowfallback.py` 新增 `neg_row_align`（W=7 f32 输入 28B、W=1 f32、W=7 f16 输入 14B、输入对齐但输出 u8 W=4 4B、GC compile 路径、W=64 正例）→ **16/16 PASS**。
- 回归（10:59–11:04）：`test_xmnpu_tileir_ops.py --local-only` 51/51、`test_xmnpu_p2_probes.py` 147 PASS/0 FAIL、`test_xmnpu_tilegen.py` 190 PASS、`run_local_tests.py` 26/26 PASS（38.9s）、冻结 15 模型 `--dry-run` plan.xkg sha256+bytes 与 `p4_device_20261222_100852.json` **15/15 一致**。
