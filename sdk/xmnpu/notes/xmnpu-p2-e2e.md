# P2 e2e：TileIR 模式（`--tile-backend tileir`）物化与本地验证

> 负责人：kc-model（task-78）。更新时间：2026-12-22 05:27。
> 范围：`tools/xmnpu_e2e_model.py`、`tools/xmnpu_kgraph_bundle.py`；compile 侧由 kc-ir 负责（`tools/xmnpu_compile.py`）。未触设备、未改 m1 主报告、未 git 提交。

## 1. 背景与目标

P2 集成落盘后，`compiled` 可含 `tile_funcs`（`tile_pointwise`/`tile_reduce` 生成内核集合）与
`tile_elf`（per-graph 确定性名 `tile_<md5[:12]>.elf`）。compile CLI 在 `out_dir/elfs/` 写该 ELF，
但 `e2e_model.materialize_elfs` 与 `kgraph_bundle.materialize_elfs` 原先只处理 elem/phase 动态 ELF，
导致 plan 中 tile ELF token 报 missing、bundle 报 `E_BUNDLE`、preflight 报 `PLAN_ELF_UNRESOLVED`。
本次适配：两处物化增加 `compiled["tile_funcs"]` → `xmnpu_tileir_ops.write_tile_elf(compiled, elf_dir)`，
命名/目录与 plan 内 `tile_elf` 对齐；e2e 增加 `--tile-backend {off,tileir}` 透传；reports/manifest 记录
`tile_backend` 与 `tile_elf`（name/path/bytes/sha256）。

## 2. 代码改动

### 2.1 `tools/xmnpu_e2e_model.py`
- `materialize_elfs(...)`：在 elem/phase 分支后新增 `if compiled.get("tile_funcs"):`
  调用 `xmnpu_tileir_ops.write_tile_elf(compiled, elf_dir)`，追加
  `dynamic` 条目 `{"kind":"tile","path":...,"file":...,"bytes":...,"sha256":...}`；异常记入 `errors`
  （不静默忽略，`E_ELF_DYNAMIC`）。
- `run_case(..., tile_backend: str = "off")`：
  - `XC.compile_model(..., tile_backend=tile_backend)`；
  - report 顶层/summary 记录 `tile_backend`；`checks.compile` 记录 `tile_backend`、`tile_elf`
    （来自 compile report）；summary 记录 `tile_elf`；
  - CLI 新增 `--tile-backend {off,tileir}`（默认 `off`，旧行为/plan 不变），main 透传给 `run_case`；
    `_print_report` 在非 off 时打印 tile backend/ELF 信息。
- 无新依赖；不触 `extract_compile_parts`/compare/tolerance 逻辑；默认 off 不产生 tile dynamic ELF。

### 2.2 `tools/xmnpu_kgraph_bundle.py`
- `materialize_elfs(...)`：同样新增 tile 物化分支（同一 `write_tile_elf`/`elf_dir`）；
  dynamic 列表 `kind="tile"`，后续 token 解析命中 `compiled_dynamic`。
- `export_runtime_bundle(...)` manifest 新增：
  - `tile_backend`（默认 `"off"`，来自 compile report）；
  - `tile_elf`: `{name,file,path,bytes,sha256}`（从 `elf_info.resolved` 回填；无 tile 时为 `null`）。
- CLI 新增 `--tile-backend {off,tileir}` 透传 `XC.compile_model`（tileir 仍须 `--lowering p1`）。

## 3. 本地验证证据（`/tmp/xmnpu_p2_e2e_0439`）

### 3.1 googlenet off / tileir 编译
- off：`status=ok`，plan_bytes=3,070,977，sha256 前 16 `0fd768a73ce0350d`（基线不变），
  `tile_elf=None`，interp 输出 `prob_1` (1,1000) float16。
- tileir：`status=ok`，plan_bytes=3,071,933，sha256 `b89729e8766096dc`，
  `tile_elf=tile_c28ec5ad19bc.elf`（37,144 B，sha256 `7bbb902738b942ac6df2680a470443cb2e891e05b1e9d258f64ec795663db32f`），
  `tile_funcs` 57 节点、fallback 0；`report.tile_elf` path 位于 `out_dir/elfs/`。
- 输出逐位一致：`interpret_result["outputs"]["prob_1"].tobytes()` off == tileir
  （`max_abs=0.0004986226558685303`、`max_ulp=6`、`max_ulp_nonzero=6`、`fail_count=0`；
  `count_nonzero(a!=b)=1000` 仅因两侧同为 NaN 时 NaN!=NaN，字节序列完全一致）。
- densenet121：off plan `0ab231787ced5737` / tileir plan `74a6edaf405d79e0`;
  tile ELF `tile_861b64d7bd92.elf`（235,800 B，sha256 `ceb5e531228921e0…`）；输出 `fc6_1` 字节逐位一致。

### 3.2 e2e local-only
- off 基线：`tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models googlenet --local-only --work-root /tmp/xmnpu_p2_e2e_0439/work_off --report-dir /tmp/xmnpu_p2_e2e_0439/reports_off`
  → `status=pass local=True guard=True`；plan `0fd768a73ce0350d`；guard errors=0 waived=1974；local compare 通过。
- tileir：同命令加 `--tile-backend tileir` → plan `b89729e8766096dc`；`checks.elfs.dynamic`
  含 `elem_89eb343f.elf` + `tile_c28ec5ad19bc.elf`，resolved 中 tile 条目
  source=`compiled_dynamic`、37144 B、sha `7bbb9027…`；local compare 与 off **完全相同**
  （`summary.compare` 全等：max_abs 0.0004986226558685303 / max_ulp 6 / fail 0 / finite 1000）。
- **阻塞（预期，待 kc-guard task-77）**：tileir local-only 当前 `status=fail`，唯一 blocker 为
  `E_GUARD_PREFLIGHT errors=4`：`ISA_CTRL_UNVERIFIED x100`、`ISA_SYNC_UNVERIFIED x450`
  （waived=1974；新 tile ELF 的 provenance/规则尚未注册）。拿到 task-77 静态守卫更新后重新跑即可 PASS；
  在此之前不触设备、不把该 draft 报告当通过报告。
- 当前临时报告：`/tmp/xmnpu_p2_e2e_0439/reports/m1_googlenet.json`（未写 `models/reports/m1_googlenet.json`；
  原 m1 主报告 sha256 `acabf500e207d054…` 前后不变）。

### 3.3 bundle 路径
- `XC.compile_model("models/prepared/googlenet.onnx", precision="f16", lowering="auto", out_dir=..., emit_ir=True, emit_plan=True, bundle_dir=..., bundle_preflight=False, tile_backend="tileir")`
  → status ok / `bundle_ok=True`；manifest `tile_backend="tileir"`，
  `tile_elf={name:tile_c28ec5ad19bc.elf, path:elfs/tile_c28ec5ad19bc.elf, bytes:37144, sha256:7bbb9027…}`；
  `elfs.dynamic` 含 `{kind:"tile",...}`；`missing=[]`、`errors=[]`、`issues=[]`；ELF 文件存在 37,144 B。
  （`bundle_preflight=False` 仅因 task-77 guard provenance 未到；provenance 更新后应能用默认 preflight=True。）
- `tools/mlvenv/bin/python tools/xmnpu_kgraph_bundle.py models/prepared/googlenet.onnx --out ... --lowering p1 --tile-backend tileir --no-preflight --json`
  → exit 0；manifest `tile_elf` 同上；resolved=16（含 tile ELF），missing/errors=[]，文件 37144 B。

### 3.4 回归
- `tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py` → **27/27 PASS**。
- `tools/mlvenv/bin/python tools/test_xmnpu_kgraph_bundle.py` → 51 passed / 2 failed：
  - `mnist_elfs_present` 与 `compile_bundle_report` 失败因 mnist 当前 bundle `elfs.resolved` 为 5 个
    （含 `demo_add_f16_max.elf`），测试硬编码期望 4；tile_backend=off 时本次改动不写 tile 条目。
    判定为 mnist 当前 plan（`5c650c47…`）增 ELF 的旧断言，待 lead/kc-ir 确认更新；不影响 off/tileir 路径功能。

## 4. 待办与限制

- 等 kc-guard **task-77** 落盘 tile ELF provenance / guard 规则；之后重跑 googlenet `--tile-backend tileir --local-only`
  期望 `status=pass`，将新报告另存 `models/reports/p2_googlenet_tileir_local.json`（不覆盖 m1 主报告），
  并重测 bundle 默认 `preflight=True`。
- 真机执行待 lead 明确放行；本代理不改 `tools/xmnpu_compile.py`（kc-ir 主责）、`tools/xmnpu_tilegen.py`、
  `tools/xmnpu_guard.py`/`xmnpu_preflight.py`（kc-guard 主责）、不修改 m1 报告。
- 未提交 git；打包/SDK 同步待最终验收后按 lead 指示处理。

## 5. task-77 provenance 落盘后的复测（2026-12-22 05:23–05:27，PASS）

kc-ir 落盘 `tools/xmnpu_tileir_provenance.py` 并改 `xmnpu_tileir_ops.write_tile_elf` 同步写
`tile_<12hex>.recipe.json`；kc-guard 接入 recipe 重放 + 结构校验。复测结果（无设备，新 workroot
`/tmp/xmnpu_p2_e2e_0500`）：

- **e2e googlenet tileir local-only PASS**：
  `tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models googlenet --local-only --tile-backend tileir --work-root /tmp/xmnpu_p2_e2e_0500/work --report-dir /tmp/xmnpu_p2_e2e_0500/reports`
  → `status=pass ok=True local=True guard=True`；plan `b89729e8766096dc…`（3,071,933B，
  5283 nodes，split 3000）；`prob_1` max_abs=0.0004986226558685303、max_ulp=6、fail=0
  （与 off 逐位/数值一致）；guard `ok=True errors=0 warnings=1(PLAN_LARGE_INSTANTIATE) waived=2524 missing=0`。
- 物化文件：`/tmp/xmnpu_p2_e2e_0500/work/googlenet/elfs/tile_c28ec5ad19bc.elf` 37,144B
  sha256 `7bbb902738b942ac6df2680a470443cb2e891e05b1e9d258f64ec795663db32f`；
  `tile_c28ec5ad19bc.recipe.json` 12,164B。staging 只推 ELF、不推 recipe（preflight 在 host elfs
  目录读 recipe，属预期）。
- 报告另存 `models/reports/p2_googlenet_tileir_local.json`（201,650B，sha256 前缀 `e4096e3b…`）；
  原 `models/reports/m1_googlenet.json` 保持 device pass / off plan `0fd768a7…` 未改。
- **bundle CLI 默认 preflight PASS**：`xmnpu_kgraph_bundle.py models/prepared/googlenet.onnx --out /tmp/xmnpu_p2_e2e_0500/bundle_cli --lowering p1 --tile-backend tileir --json`
  → exit 0；preflight targets=17/plans=1/elfs=16/errors=0/warnings=1/waived=2524/missing=0；
  bundle `elfs/` 含 `tile_c28ec5ad19bc.elf` + `tile_c28ec5ad19bc.recipe.json`（37,144B/12,164B）。
- **compile_model bundle_dir 默认 preflight PASS**：`XC.compile_model(... lowering="p1", out_dir=..., bundle_dir=..., bundle_preflight=True, tile_backend="tileir")`
  → `status=ok`、`bundle_ok=True`、`report.tile_elf` 37,144B、manifest `tile_backend=tileir` 且
  `tile_elf={name,file,path,bytes,sha256}`；`out_dir/elfs` 与 `bundle/elfs` 均含 elf+recipe。
- 回归：`test_xmnpu_e2e_model.py` 27/27、`test_xmnpu_kgraph_bundle.py` 53/53（lead 已修旧断言）、
  `test_xmnpu_preflight.py` 28 OK（05:03 基线；最终以 lead/kc-guard 全回归为准）。
- **densenet121 tileir local-only PASS（05:29）**：
  `--models densenet121 --local-only --tile-backend tileir` → `status=pass local=True guard=True`；
  plan `74a6edaf405d79e0…`（4,357,751B）；`fc6_1` max_abs=0.021592140197753906、max_ulp=11634、
  fail=0；guard errors=0 warnings=1(PLAN_LARGE_INSTANTIATE) waived=4216 missing=0；
  `elfs/tile_861b64d7bd92.elf` 235,800B + `.recipe.json` 83,285B（另有既有 `tile_pointwise_f32.elf`）。
  新报告 `models/reports/p2_densenet121_tileir_local.json`（不覆盖 m1 主报告）。
- **off vs tileir 逐位一致复核（05:30，`compile_model(run_reference=True)`，同工具同输入）**：
  googlenet `prob_1` 输出字节 sha256 两者均 `9e7a5ed77ee03ff5…`；densenet121 `fc6_1` 两者均
  `4eb15748f2cf4c63…`；均 `BYTE_EQUAL=True`（两模式同一 interpret 输出逐位一致，plan 字节不同仅
  tile 节点 kernel 名不同）。
- **kc-guard task-77 复核通过（05:43）**：googlenet tile ELF 37,144B sha `7bbb9027…` recipe 12,164B
  (25 funcs, waived=275)；densenet121 tile ELF 235,800B sha `ceb5e531…` recipe 83,285B
  (162 funcs, waived=1782)；进程/字节重放均通过。plan-only preflight：googlenet PASS errors=0
  warnings=1 waived=1262，densenet PASS errors=0 warnings=1 waived=2108（与 e2e plan+ELF 显式汇总
  2524/4216 的差异仅计数口径）。guard 103/103、preflight 30/30、QA 26/26 PASS；notes
  `notes/xmnpu-guard.md` §9.28 已记录；staging 仍仅推 ELF，recipe 留 host elfs 目录。
- 仍限制：没有真机 A/B（本任务只 local-only）；全模型性能与 Gate M2 需后续真机窗口；未提交 git。

## 6. 离线 P2 性能基准准备（2026-12-22 04:58，只读/offline，无设备）

**源数据**：`/tmp/xmnpu_p2_e2e_0439/p2_bench_offline.json`（由本地编译 plan 解析，
相同工具版本；off 与 tileir 的编译产物均在 `/tmp/xmnpu_p2_e2e_0439`）；整理副本
`models/reports/p2_bench_offline.json`。基线设备耗时取自现有 m1 PASS 报告绑定工作目录的
`device.log`（`midaGraphInstantiate`/`LaunchGraphAsync` 行），非本次新测。

| 模型 | off/tileir plan sha | plan bytes | 节点数 | 有 dispatch 节点 | dispatch 和 | 新 tile 节点/占比 | 新 tile dispatch/占比 | 唯一 tile kernel | tile ELF |
|---|---|---|---|---|---|---|---|---|---|
| mnist | `5c650c47…` / `7cff53d7…` | 26,354 / 26,398 | 49 / 49 | 49 / 49 | 207 / 207 | 5 / 10.20% | 65 / 31.40% | 5 | `tile_da205394bd05.elf` 8,144 B |
| googlenet | `0fd768a7…` / `b89729e8…` | 3,070,977 / 3,071,933 | 5,283 / 5,283 | 5,257 / 5,257 | 404,192 / 404,192 | 57 / 1.08% | 6,328 / 1.57% | 25 | `tile_c28ec5ad19bc.elf` 37,144 B |
| densenet121 | `0ab23178…` / `74a6edaf…` | 4,353,095 / 4,357,751 | 8,042 / 8,042 | 8,041 / 8,041 | 365,263 / 365,263 | 363 / 4.51% | 91,887 / 25.16% | 162 | `tile_861b64d7bd92.elf` 235,800 B |

完整 sha256 / 各 kernel 映射见 `models/reports/p2_bench_offline.json`。tile ELF sha256：
mnist `dd2a83a586effa109b723676c9ed003a45896803a1793e00ab11d339b41475ce`；
googlenet `7bbb902738b942ac6df2680a470443cb2e891e05b1e9d258f64ec795663db32f`；
densenet121 `ceb5e531228921e0804fc311ab3c76f10cd16d743432baf02e1ce8ce00679401`。

**off 基线设备耗时（已有 m1 报告，split=3000 分段）**：

| 模型 | 分段 | instantiate 合计 ms | sync 合计 ms | run 计算合计 ms | device.log `elapsed_s`（含加载/IO） |
|---|---|---|---|---|---|
| mnist | 1 | 6.967 | 1.494 | 8.461 | 0.161 |
| googlenet | 2 | 245.915+269.900=515.815 | 124.316+61.070=185.386 | 701.201 | 4.235 |
| densenet121 | 3 | 419.719+467.788+298.976=1,186.483 | 64.278+54.867+32.459=151.604 | 1,338.087 | 6.447 |

**离线结论（预计时延，尚未真机 A/B）**：
1. 当前 tileir 后端对这三个模型是**逐节点 1:1 替换**：节点数、有 dispatch 节点数、
   dispatch 总和与 off **完全相同**；仅把被替换的 DemoAdd 节点换为 `tile_<hex>.elf` kernel
   （mnist DemoAdd 20→15；googlenet 4,238→4,181；densenet121 7,470→7,107）。因此
   **无 plan 节点数/launch 降低**，无法从 plan 推出整模型加速；预计时延与 off 同量级，
   差异只可能来自单个 tile kernel 的 body/内存效率与 launch 行为。
2. 单 kernel 参考（`notes/xmnpu-tileir.md` §6、`artifacts/xmnpu/tileir/perf.json`）：
   tileir add 0.82 ms（112 words）vs 手写 demo 0.91 ms（约 0.90×，满足 P2 ≥70–80% 手写目标
   的单 kernel 参考）。整模型若按 dispatch 桶估：mnist tile 占 dispatch 31.4%（max 5 节点）、
   densenet121 25.2%、googlenet 1.6%；但 launch/instantiate/IO 占主（如 googlenet 基线
   instantiate+sync 0.70 s、elapsed 4.24 s），且总节点不变，**预计整模型 wall 改善不显著
   （0–数 %，mnist 已 ~8.5 ms/49 节点，噪声主导）**，须以后续真机 A/B 数据为准。
3. 性能 Gate M2（生成内核性能 ≥70–80% 手写）目前仅单 kernel 探针达标，
   整模型需等：更多 tile 融合/节点减少、GEMM/Conv 生成覆盖并做 A/B 基准；
   真机测试需 lead 放行且 provenance（task-77）入册后执行；本代理未触设备。
