# P3 通用内存规划（`tools/xmnpu_memplan.py`）

> task-81 `p3-memory` + task-88（FSR4 1080p 路线/自动分段/staging）+ task-96（M3 收尾：regions 内存优化/pack_in/IO 常驻/batch runner）+ task-104（写覆盖证明修复与默认 memplan 4.11×，见 §3.8；真机抽验 6/6 PASS 见 §3.8.1）· tree `tree-2cd485ec1476b647` · P3 阶段 · 本地/离线为主；真机仅经 lead 批准窗口执行（FSR4 1080p PASS 见 §3.6、旧 regions 抽验 FAIL 见 §3.7.4、IO A/B 见 §3.7.5/`notes/xmnpu-p3-bench.md`、task-104 真机抽验 PASS 见 §3.8.1）
> 交付文件：`tools/xmnpu_memplan.py`、`tools/test_xmnpu_memplan.py`、`tools/xmnpu_p3_compare.py`、
> `tools/test_xmnpu_p3_compare.py`、`tools/xmnpu_p3_compat.py` / `tools/test_xmnpu_p3_compat.py`（task-86）、
> `tools/xmnpu_fsr402_full.py`（1080p route/stage-only/`--device-verify-1080p`、pack_in/IO flags 小 hunk）、
> `tools/npu/src/xmnpu_kgraph_run.cpp`（`--batch` 常驻 runner + in-file 路径缓存，opt-in）、本笔记、
> `notes/xmnpu-p3-bench.md`（P3 基线/真机/IO 汇总）；
> 报告 `models/reports/p3_compare_queue.{json,md}`、`p3_plan_manifest.json`、`p3_fsr4_1080p_route.json`
> （以及 `p3_memory_summary.json`、`p3_bench_io.json`）
> 共享文件小 hunk：`tools/xmnpu_compile.py`（`--memplan` flag 与 compile_model(..., memplan=False) 调用；已与 kc-ir 协调）
> 关联：`notes/xmnpu-general-compiler-roadmap.md` §P3、`notes/xmnpu-p3-passes.md`、
> `notes/xmnpu-p3-fusion.md`（conv_affine / 6 模式对照）、`notes/xmnpu-p3-autosplit.md`（大图自动分段）

## 1. 目标与设计

在现有 `.xkg` plan 文本格式（`buf NAME SIZE in|out|zero` / `node ...` / `edge ...` / `subbuf NAME PARENT OFF SIZE`）之上，
实现 **liveness 驱动的 arena/偏移复用内存规划**，输出仍是原 runner/guard/preflight 能直接加载的 plan 文本：

- **常量/模型输入常驻 top-level**：`buf ... in`（plan 输入）与 `hex:` 初始化缓冲不进入 arena；模型输入与图输出
  （`comp["outputs"]` 与 `io_layout` 输出）保持 top-level（e2e staging 的 `parse_plan` 只接受顶层 buf 作为 IO）。
- **只读共享**：内容字节完全相同的只读常量 buffer 合并为 `subbuf <dup> <canonical> 0 <size>`；
  所有初始化为 `zero` 且从未被任何节点写入的只读零缓冲共享到同一个顶层 `buf __zero0 <max_size> zero`。
- **临时 buffer（temp）**：仅使用零初始化 arena 顶层 `buf __arena0 <size> zero` + `subbuf NAME __arena0 OFF SIZE`；
  按 plan 节点序计算 `[producer_node, last_read_node]` 活跃区间，用 best-fit 分配器（默认 `--align 4096`）打包；
  槽位复用后追加强边 `edge <prev_user> <new_producer>`（`--strong-edges`），每个前序 user 一条，确保运行时
  不会在旧数据仍被异步消费时覆盖新数据。
- **已有 `subbuf`**：原样保留并 pin 其 parent 与自身（当前 15 个 M1 模型 plan 中无既有 subbuf，但规则保留）。
- **安全不变量**：读先于生产者（read_before_write）、无生产者、未知 init 类型、多生产者（multi_producer）、
  只读 hex 大小不符、已有 subbuf 父子、显式 `pin_names` 的 buffer 一律 pin 在 top-level；arena 内 sub-buffer
  重叠字节的活跃区间必须不相交（否则 `E_MEM_OVERLAP`）；节点文本、已有 subbuf 行、原 `edge` 逐字节保留；
  plan 中所有节点引用可解析且 subbuf 位于 parent 内。写回前 `_verify_rewritten_plan` 做独立重解析/引用/重叠校验。
- **不改默认输出**：`plan_memory()` 默认 `apply=False`（纯分析、不改 `comp`）；`apply=True` 只改
  `comp["plan"]` 并写 `comp["memplan"] = result.to_dict()`，不改 `comp["bufs"]` / `["nodes"]` / `["aliases"]`；
  默认编译（不加 `--memplan`）输出逐字节不变。重复 apply 抛 `E_MEM_ALREADY_PLANNED`。
- **自包含**：模块只用 Python 标准库；CLI 需要编译分析时延迟导入 `xmnpu_compile` / `xmnpu_graph_compiler`。

### 1.1 API

```python
import xmnpu_memplan as MP
comp = GC.compile_graph(legacy_ir)          # 或经 compile_model 得到的结果
res = MP.plan_memory(comp, apply=False)     # 只分析，不改 comp
print(res.stats, res.warnings[:5])
mp = MP.plan_memory(comp, apply=True)       # 写回 comp["plan"] + comp["memplan"]
MP.analyze_liveness(comp)                   # 每 buffer 的 kind/大小/producer/首末读写/pin 原因
```

- 选项（`plan_memory` 参数 / CLI）：`align=4096`、`pin_names=None`、`zero_dedup=True`、`share_readonly=True`、
  `share_arena=True`、`strong_edges=True`、`arena_name="__arena0"`、`zero_name="__zero0"`、`apply=True`、
  `include_liveness=False`；任一项可关闭用于 A/B 对比。
- 诊断：`E_MEM_ALIGN/ALREADY_PLANNED/COMPILE/INPUT/OVERLAP/PARSE/PLAN/UNEXPECTED/VERIFY`；
  警告：`W_MEM_COMP_ALIAS_ONLY/EDGE_SKIP/HEX_SIZE/MULTI_PRODUCER/NO_PRODUCER/OUTPUT_MISSING/PIN_MISSING/
  READ_BEFORE_WRITE/SIZE_MISMATCH/UNKNOWN_BUF/UNKNOWN_INIT/ZERO_UNKNOWN`。
  `to_dict(include_liveness=False)` 中 `warnings` 序列化上限 32 条，并给出 `warnings_total` / `warnings_truncated` /
  `stats.warning_counts`。
- `MemPlanResult`：`stats / warnings / notes / plan_text / plan_changed / applied / liveness`；`to_dict()` 为 JSON 安全。
- 关键 stats 键：`plan_sha256_before/after`、`buf_lines before/after`、`buf_bytes before/after`、`saved_bytes`、
  `saved_pct`、`kept_bufs/bytes`、`pinned_bufs/bytes/pinned_by_reason`、`output_buffers`、`subbuf_lines before/after`、
  `node_lines`、`edge_lines before/after`、`reuse_edges_added`、`plan_bytes before/after`、`readonly{...}`、
  `zero{...}`、`arena{...}`、`existing_alias_parents`、`warnings`、`warning_counts`。
- CLI：

```bash
tools/mlvenv/bin/python tools/xmnpu_memplan.py MODEL [--precision f16|f32] [--default-batch 1]
    [--tile-backend off|tileir] [--align 4096] [--no-readonly-share] [--no-zero-dedup] [--no-arena]
    [--no-strong-edges] [--out-plan FILE] [--json] [--out-json FILE]
tools/mlvenv/bin/python tools/xmnpu_memplan.py --models a,b,c ...     # 逗号分隔模型 id
tools/mlvenv/bin/python tools/xmnpu_memplan.py --all-m1 ...           # 读取 models/reports/m1_<id>.json 的 15 个模型
```

`--memplan` 已在 `xmnpu_compile.compile_model(..., optimize=False, passes=None, memplan=False)` 中 opt-in 接入：
编译成功并在写 `plan_text` 前 `optimize_graph`（若开启）→ lowering → compile_graph → `plan_memory(comp, apply=True)`
→ `report["memplan"] = mp.to_dict()`，CLI 需同时给出 `--json` 时可见。

## 2. 15 个 M1 模型离线基线

方法：对每个 prepared ONNX（`models/prepared/<id>.onnx`）按 M1 报告记录的 `precision`（均 f16）与 `tile_backend`
（googlenet/densenet121 为 `tileir`，其余 `off`）调用 `compile_model(..., run_reference=False)` 生成 comp，再在内存中
`plan_memory(comp, apply=False)` 分析。`bufB 前→后` 为 plan 顶层 buf 总字节数（含 in/out/hex/zero/arena 等所有
plan `buf` 行；arena 按 `__arena0` 尺寸计），`planB` 为 plan 文本字节数（arena 子 buffer + 强边会增文本），
`warn` 为分析警告计数（`MULTI`=multi_producer, `RBW`=read_before_write）。

| 模型 | buf 行 前→后 | bufB 前→后 | 节省 | planB 前→后 | edge 前→后 | 节点 | arena 尺寸 / 原 temp 字节 | warnings | 耗时 | backend |
|---|---|---|---|---|---|---|---|---|---|---|
| candy | 7255→4237 | 1142.0M→841.8M | 26.3% | 10912269→11168024 | 26861→32327 | 23262 | 12.5M / 201.6M | MULTI:16795 | 2.31s | off |
| densenet121 | 2435→1400 | 677.5M→392.4M | 42.1% | 4357751→4445319 | 8450→9909 | 8042 | 33.7M / 249.4M | MULTI:6410, RBW:17 | 2.38s | tileir |
| efficientnet_lite4 | 11147→6775 | 520.4M→422.0M | 18.9% | 30676268→31620153 | 43580→52084 | 38606 | 8.8M / 101.2M | MULTI:29157, RBW:3 | 6.46s | off |
| emotion_ferplus | 376→198 | 41.8M→33.4M | 20.2% | 615429→640296 | 1060→1378 | 937 | 1.7M / 7.9M | MULTI:654, RBW:4 | 0.44s | off |
| googlenet | 2202→798 | 761.1M→158.0M | 79.2% | 3071933→3236419 | 6358→8999 | 5283 | 31.4M / 623.9M | MULTI:3375, RBW:93 | 0.58s | tileir |
| inceptionv1 | 2201→828 | 730.8M→151.1M | 79.3% | 2899232→3056430 | 6067→8689 | 5002 | 30.2M / 596.7M | MULTI:3165, RBW:93 | 0.57s | off |
| mnist | 63→19 | 0.7M→0.4M | 45.8% | 26354→31347 | 59→127 | 49 | 0.09M / 0.5M | — | 0.01s | off |
| mobilenetv2 | 2726→1030 | 257.0M→221.0M | 14.0% | 6862858→7074251 | 13179→16448 | 11380 | 6.4M / 40.9M | MULTI:9072 | 1.71s | off |
| mosaic | 7255→4237 | 1142.0M→841.8M | 26.3% | 10912269→11168024 | 26861→32327 | 23262 | 12.5M / 201.6M | MULTI:16795 | 1.60s | off |
| resnet18_v2 | 864→398 | 158.8M→108.7M | 31.6% | 2197441→2268968 | 3772→4590 | 3242 | 6.4M / 43.9M | MULTI:2555, RBW:9 | 0.68s | off |
| shufflenetv2 | 645→517 | 72.9M→62.8M | 13.9% | 2896267→2909522 | 10461→10699 | 5997 | 2.0M / 11.3M | MULTI:5501, RBW:9 | 0.45s | off |
| squeezenet11 | 938→282 | 96.7M→57.6M | 40.4% | 1357014→1449700 | 2570→3703 | 2176 | 3.2M / 40.8M | MULTI:1351, RBW:18 | 0.19s | off |
| super_resolution | 406→279 | 145.2M→125.1M | 13.8% | 3240726→3243163 | 7286→7290 | 6519 | 6.4M / 16.1M | MULTI:6251, RBW:1 | 0.40s | off |
| tinyyolov2 | 10753→4399 | 257.8M→167.3M | 35.1% | 7086632→7848998 | 16714→29014 | 12250 | 22.2M / 113.9M | MULTI:5075, RBW:12 | 1.88s | off |
| ultraface_rfb320 | 628→437 | 88.6M→67.9M | 23.3% | 979993→995461 | 2301→2587 | 1882 | 1.8M / 17.6M | MULTI:1406, RBW:1 | 0.23s | off |
| **合计** | **52645→29844** | **6093.2M→3651.4M** | **40.1%** | — | — | — | — | — | — | — |

说明与解读：

- **内存节省**：15 模型 plan 顶层 buffer 总字节 6093.2MB → 3651.4MB（-40.1%，约 1.67× 改善）；单模型 13.8%–79.3%。
  基线主要是现有 `pack_arena` 的显式 arena 规划，本实现在其之上进一步做只读常量去重 + 零缓冲共享 + temp
  best-fit 打包，以 plan 文本/list 形式呈现。
- **节点数不变**（只做内存/偏移，不改算子图）；edge 增加来自 arena 复用强边与 `zero`/只读别名（`subbuf` 不新增
  原 `edge`），文本字节约 +1%–11%（equivalence 运行行为不变，`--no-strong-edges` 可去掉复用强边对比）。
- **MULTI/RBW 警告**：来自既有图编译器 plan 中同一 buffer 被多节点写或先读后写的模式；这些 buffer 被保守 pin 在
  top-level，因此不会进入 arena 复用（这也是 mnist/super_resolution 节省幅度较小的原因）。可在后续结合图改写
  减少此类模式以进一步打包。
- `efficientnet_lite4` 基线编译耗时 6.46s（模型 38k 节点）；15 模型完整离线分析总计约 20s 墙钟。

## 3. 本地一致性与回归证据

### 3.1 guard / preflight / staging / interpret（纯本地，无设备）

- `tools/test_xmnpu_memplan.py` 内对 15 模型中的 10 个（mnist、super_resolution、googlenet、mobilenetv2、
  emotion_ferplus、resnet18_v2、squeezenet11、tinyyolov2、candy、densenet121）验证：改写 plan 可被
  `xmnpu_e2e_model.parse_plan` 接受、`materialize_elfs` 成功、`run_guard_preflight(...)` 返回 `ok=True`；
  同时覆盖 CLI、默认 plan sha 不变、`--memplan` opt-in 才生效等。
- 4 模型完整 local-only e2e（`xmnpu_e2e_model.run_case(mode="local")`，host 参考 + interpret + guard + preflight +
  IO 契约；`device.ran=False`），base（默认）vs `--memplan` 的数值对比结果完全一致：

| 模型 | base plan_sha256 | memplan plan_sha256 | max_abs | max_ulp | fail_count | outputs_equal |
|---|---|---|---|---|---|---|
| mnist | 5c650c473905… | 995356b00778… | 0.005829215049743652 | 10.0 | 0 | True |
| super_resolution | baa804278ab7… | f67912210cc5… | 0.0019354820251464844 | 6519.0 | 0 | True |
| googlenet | 0fd768a73ce0… | d997be2d0063… | 0.0004986226558685303 | 6.0 | 0 | True |
| mobilenetv2 | 04a6102f86d8… | c32bc22302c9… | 0.04232311248779297 | 14718.0 | 0 | True |

（`outputs_equal=True` 表示逐输出 name/max_abs/mean_abs/bitwise_exact/test_dtype/ref_shape/close_frac 全等；
两路都通过全部 local checks：golden/compile/io_contract/local/elfs/guard/staging，且 device check 记录
`{"ran": False, "reason": "local-only mode"}`。）

### 3.2 测试与回归

```bash
tools/mlvenv/bin/python tools/test_xmnpu_memplan.py     # 23/23 passed in 34.98s（含 pack_in_buffers 3 项）
# 其中 test_local_e2e_mnist_memplan_bitwise_same 26.33s（4 模型 base+mem 各跑一次 local e2e）
```

| 套件（2026-12-22 12:56 打包改动后全量回归） | 结果 |
|---|---|
| `tools/test_xmnpu_memplan.py` | 23/23 PASS（38.08s，含 pack_in_buffers 3 项） |
| `tools/test_xmnpu_passes.py` | 24/24 PASS（23.52s，含 conv_affine） |
| QA `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS（38.4s） |
| `tools/test_xmnpu_guard.py` | 136/136 PASS |
| `tools/test_xmnpu_preflight.py` | 35/35 PASS（2.56s） |
| `tools/test_xmnpu_lowering.py` | 99/99 PASS |
| `tools/test_xmnpu_compile.py` | 28/28 PASS |
| `tools/test_xmnpu_ir.py` | 34/34 PASS（6.02s，含 kc-ir 最新改动） |
| `tools/test_xmnpu_p3_compare.py` | 14/14 PASS（20.25s，含 pack_in_buffers opt-in 与 FSR4 1080p route） |
| `tools/test_xmnpu_p3_compat.py` | 5/5 PASS（8.09s；f16/opt/memplan 逐位、f32 非量化、int8 语义） |
| `tools/test_xmnpu_p3_autosplit.py` | 16/16 PASS（`notes/xmnpu-p3-autosplit.md`） |
| `tools/test_xmnpu_fsr402_full.py`（默认本地） | 6/6 PASS（含 64x40/320x240/320x240_full；2026-12-22 14:06 复核 ALL TESTS PASSED） |
| `tools/test_xmnpu_fsr402_chunks.py` | 5/5 PASS（1.99s）；`--full` 6/6 PASS（105.85s，含 1080p p1/p12/p13 单 pass golden 0 mismatch） |
| `tools/test_xmnpu_fsr402_body.py --selftest` | PASS（8 passes + decomp + plan/ELF/emit，6.34s） |
| `tools/test_xmnpu_fsr402_ct2d.py --local-only --shape both` | PASS（p11/p13 0 mismatch） |
| `tools/test_xmnpu_fsr402_exact_ct2d.py --local-only` | 18/18 PASS（离线，--verify 才触设备） |

复现要点：所有 e2e 均显式 `mode="local"` / `--local-only`，不调用 adb，不访问设备；测试脚本读取
`models/prepared/<id>.onnx` 与 `models/reports/m1_<id>.json`（只读），临时输出均在 `/tmp` 或 `tempfile`。

### 3.3 FSR4 4.0.2 1080p 路线、自动分段与 staging 演练（task-88，纯离线）

**现状**：FSR4 4.0.2 全链（`tools/xmnpu_fsr402_full.py`）仅在 64x40/320x240/480x360/640x480/960x544 跑过本地+真机（960x544 真机
14/14 pass、88.3s、12 段）；1920x1080 此前只做离线 compile-only。`tools/xmnpu_fsr402_exact_e2e.py` 仅适用于 64x40/320x240
（phase 内核 W*C<=2048、p3/p6 host 预打包），1080p 整链必须走 `xmnpu_fsr402_full.py`。

**1080p 编译/内存（实测 6 次，稳定）**：
- 构建 5.5–6.3s、compile 4.3–4.5s、pack_arena 15.9–16.5s，总 25.9–26.7s。
- IR nodes=128,698、inputs=12,019、plan=99,051,566B（手动 split3000）/116,545,542B（arena plan）；plan_nodes=185,541、
  edges=537,496；logical buf_bytes=37,971,880,720B → arena plan 总量 **2,056,097,616B**（arena 84,062,208B / zero 8,294,400B /
  kept 1,963,741,008B），相对逻辑 buffer **18.47×** 缩减；kept 含 63,102 hex 常量和 14 输出（101.66MB）。
- **自动分段（无需手工 `--split-nodes`）**：`XC.compute_plan_segmentation(plan, split_nodes=None)` → `triggered=true`，
  `reason="plan exceeds node threshold and arg-byte limit"`，`split_nodes=3000`，`clamped=false`，**62 段**，
  `max_segment_nodes=3000`，`max_segment_arg_bytes_est=1,169,152`（≤ arg_bytes_limit 1,622,452；plan_arg_bytes_est=63,574,416；
  实测单次 instantiate 上限 nodes=7081 / arg_bytes=1,622,452），`issues=[]`、`ok=true`，
  `runner_args=["--split-nodes","3000","--no-inspect"]`；与手动 split 3000（62 段）完全一致。报告写入
  `models/reports/p3_fsr4_1080p_route.json`（sha256 `0be5f1965093ae8e697b3fbd3da63991bbd05b260e501958cf1348a47e074a4e`）。
- **推送方案（stage-only 实测，零 adb）**：plan 116,545,542B + 13 个 ELF（convSplitHW/demo_add_f16_add/demo_add_f16_copy/
  demo_add_f32_add/demo_add_u8_copy/dense_cvt/elem_072e8e87/elf30_gatherFloat/exact_ct2d/exact_phase_f16s8/exactconv/
  phase_d22b7d9b/quant，本地存在性校验通过）+ 63,102 个 `.bin` in-file（hex_file_bytes=**1,722,644,944B**，
  in_list.txt 63,102 行，out_list.txt 14 行，out_bytes=101,606,400B）；staging 目录
  `artifacts/xmnpu/fsr402_full/tmp/1920x1080`（演练后已清理，设备路径会重建）。推送步骤：host 生成 staging → `adb push` runner/
  plan/13 ELF → host `tar cf inputs.tar 63,102 *.bin`（约 1.72GB）单次 `adb push`，设备上 `su -c "tar -xf inputs.tar && rm inputs.tar"`
  → push in_list/out_list → `su -c` 持 `/data/local/tmp/fsr4_npu/.devlock`（`flock -x 0`）执行
  `timeout 3600 xmnpu_kgraph_run --plan plan.xkg --elf-dir .. --in-list in_list.txt --out-list out_list.txt --split-nodes 3000 --no-inspect`
  → pull 14 个输出（约 101.6MB）与 `artifacts/xmnpu/fsr402_scale/ref_1920x1080_seed0.npz` 的 fsr4_ref golden `res[i]` 逐元素比对。
- **预计耗时/安全**：按 960x544 真机 88.3s（12,871 文件加载）外推，1080p 输入加载约 320–380s、总 wall 约 **480–600s**；
  `--device-verify-1080p` 固定 timeout 3600s、**不跑 host 38GB interpret**（`host_compare=False`，只对 golden 比对），
  默认 64–960 行为不变（`verify_options`：960/480/640 auto_split False/timeout 1800/host_compare True；64/320 timeout 600）。
  `--device-verify-1080p` 内部持 `.devlock`；**需 lead 设备窗口放行**，本任务未执行任何 adb。
- 新增/改动：`tools/xmnpu_fsr402_full.py` 新增 `verify_options()`、`evaluate_compile_only(..., include_segmentation=False)`、
  `route_report_1080p()`、`verify_device(..., auto_split=None, timeout_s=None, host_compare=None, stage_only=False)`、
  CLI `--route-report`、`--device-verify-1080p`、`--stage-only`；`--shape 1920x1080 --verify` 仍拒绝并提示新 flag；
  `test_xmnpu_p3_compare.py::test_fsr4_1080p_route_and_safe_device_path` 覆盖 route 数值、stage-only 不触 adb（mock `_adb` 抛错）、
  CLI 拒绝路径。日常本地回归 `tools/test_xmnpu_fsr402_full.py` 6/6 pass（64x40 bits c2e8670c422a5b89、320x240 per-pass
  df2f33b7d7790e7f、320x240_full nodes=4133 plan=2,536,626B、compile-only plan=1,350,186B）。

**P3 真机对照队列冻结清单**：`mnist, super_resolution, emotion_ferplus, densenet121, mobilenetv2, googlenet` ×
`base, opt, memplan, affine, autosplit`（离线 30/30 ok；报告 `models/reports/p3_compare_queue.json` sha256
`ef865551…`、`p3_plan_manifest.json` sha256 `be7227d0…`）。真机队列只取 mnist/mobilenetv2/densenet121 × base/opt/memplan/affine
（opt_memplan 可选）；googlenet/densenet121 tileir base 若 P4 已验可引用 P4 证据跳过重复 base。结果字段
`bitwise_equal_to_base` 仅在 affine×densenet121 为 False（声明 `non_bitwise_allowed=True`），其余全 True；
4 模型（densenet121/mobilenetv2/googlenet/super_resolution）autosplit 报告含 `runner_args`。

### 3.4 FSR4 1080p 真机放行前就绪（preflight / 严格校验 / 独立报告 / mock-adb 演练）

`tools/xmnpu_fsr402_full.py --device-verify-1080p` 在真正执行前新增只读 preflight（失败即返回
`status=aborted_preflight` 且不编译/不推送/不运行/不重试）：

- `adb get-state` 必须为 `device`；`su -c id` 含 `uid=0`；`boot_id`、`/proc/uptime` 可读；
  `MemAvailable ≥ 3 GiB`（3,145,728 kB）；`/data/local/tmp/fsr4_npu`（或 `/data`）可用空间 `≥ 5 GiB`
  （5,242,880 kB）；`/data/local/tmp/fsr4_npu/.devlock` 存在；远端 staging 目录存在；`pidof xmnpu_kgraph_run`
  为空（无并发 runner）；host runner 存在且可执行；host staging 所在盘可用 `≥ 4 GiB`（4,194,304 kB）。
- 运行参数：shape `1920x1080`、`timeout 3600`、`auto_split=True` → `--split-nodes 3000 --no-inspect`
  （62 段，与手动一致）、`host_compare=False`（不跑主机 38GB interpret）。tar 单次 push 1.82GB（timeout
  1800s），设备 `su -c "cd <remote> && tar -xf inputs.tar && rm inputs.tar && test ! -f inputs.tar && echo TAR_OK"`（timeout 600s；严格要求输出含 `TAR_OK`，随后 `df -k <remote>` 复核解包后 `/data` 余量 `≥ 1 GiB`，记入 `rec["extract"]={"tar_ok":true,"free_kb_after_extract":…}`），runner 以
  `flock -x 0` 持 `/data/local/tmp/fsr4_npu/.devlock` 执行：
  `su -c "{ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu/fsr402_full/1920x1080 && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 timeout 3600 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. --in-list in_list.txt --out-list out_list.txt --split-nodes 3000 --no-inspect; echo RUNNER_EXIT=\$?; } 0< /data/local/tmp/fsr4_npu/.devlock"`。
- 判定（device-only，逐位对 `xmnpu_fsr402_scale/ref_1920x1080_seed0.npz` 的 fsr4_ref golden）：14 个输出
  size 必须等于 `ref.nbytes`（`size_ok`），`element_mismatch==0` 且 `bytes_mismatch==0`（无容差回退，逐位）；
  `RUNNER_EXIT == 0`；`midaGraphInstantiate` 与 `LaunchGraphAsync` 各 62 行；adb shell rc=0；post 健康检查
  （`su -c id` uid=0、`boot_id` 不变、MemAvailable 仍可读）。任一失败 `status=fail/aborted`，记录
  `abort_reason`，不重试。判断逻辑抽为纯函数 `evaluate_1080p_run()` 便于单元测试；verbose 输出对
  `dev_vs_host=None` 兼容（`host_compare=False` 时不再 `%d` 崩溃）。注意：因为 runner shell 末尾有
  `echo RUNNER_EXIT=\$?`，`adb shell` 整体 rc 不能代表 runner 退出码（被 echo 置 0）；权威判定是 stdout 中
  解析出的 `RUNNER_EXIT==0`，原始 runner stdout+stderr 完整写入 `device.log`（`r.stdout+r.stderr`，不截断）并
  复制进证据目录。kc-model 已确认其队列 12 次真机同一 `su -c "{ flock -x 0; ...; } 0< .devlock"` 写法无引号坑。
- 报告/证据：独立文件 `models/reports/p3_fsr4_1080p_device.json`（已有则 `_2`、`_2_2` 不覆盖既有）+
  `models/reports/evidence/p3_fsr4_1080p_<run_ts>/`（device.log/out_list.txt/in_list.txt/sha256sums.txt/
  report.json/report.md；sha256sums 含 plan + 13 ELF + 14 输出）；**不写 `results.json`**。
  `--device-report`/`--evidence-root` 可覆盖路径；`--shape 1920x1080 --verify` 仍拒绝并提示新 flag。
  既有 64–960 路径行为保持不变（`--device-verify 64x40/320x240/480x360/640x480/960x544` 仍 timeout 600/1800、
  host_compare=True、auto_split=False；960x544 真机 88.3s/12 段 14/14 pass）。

**mock-adb 全链 dry-run 证据（零设备访问；脚本 `/tmp/kc_p3_run/dryrun_1080p_device.py`，最终版含 TAR_OK/解包后 df 检查）**：
- mock `_adb`（get-state/boot_id/uptime/MemAvailable/df/`.devlock`/`pidof`、runner 62 行 instantiate+launch+
  `RUNNER_EXIT=0`、tar shell 返回 `TAR_OK`、df 返回 189,000,000kB、fake pull 写 golden bytes），
  `run_device_verify_1080p()` 结果 `ok=True status=pass`，`dryrun seconds=63.7`（首次冷缓存 155.0s）；
  pushes=18、pulls=14、shells=18；`tar=1,823,221,760B`、`plan=116,545,542B`
  sha256 `1eb6280deccfc3a39daf4165bd84c991c86540fcef391cc541ed242392a81bb8`；`segments=62 expected=62
  launch_count=62`；`extract={tar_ok:true, free_kb_after_extract:189000000}`；`preflight ok=True`、
  `post_check ok=True`、boot_id 未变；14 输出全 `mismatch=0`、`max_abs=0`（p0–p2 8,294,400；p3–p5 4,147,200；
  p6–p8 2,073,600；p9,p10 4,147,200；p11,p12 8,294,400；p13 16,588,800 元素）；报告
  `/tmp/kc_p3_run/dryrun_1080p/report.json`（elf_sha 13、out_sha 14）、证据
  `/tmp/kc_p3_run/dryrun_1080p/evidence/p3_fsr4_1080p_20261222_121329/`（device.log 7,020B、in_list 2,511,600B、
  out_list 277B、report.json 13,680B、report.md 3,684B、sha256sums 2,260B/28 行）。
- 13 ELF sha256（dry-run staging 实测，完整列表见 evidence sha256sums）：`convSplitHW.elf` 1c11d990…3a5e8、
  `demo_add_f16_add.elf` 1a7f6db2…b91db、`demo_add_f16_copy.elf` 0721c025…9f8d98、`demo_add_f32_add.elf`
  fdb457e0…aa84、`demo_add_u8_copy.elf` 61269f7a…7345、`dense_cvt.elf` efb5ffeb…4662、`elem_072e8e87.elf`
  14496c4c…ee1f、`elf30_gatherFloat.elf` 9f607f81…5f6c、`exact_ct2d.elf` ebe88a81…e1c、`exact_phase_f16s8.elf`
  3b0a5c21…31e0、`exactconv.elf` 80412fba…f7b2、`phase_d22b7d9b.elf` d5354d4b…c6c2、`quant.elf` 72771588…f9ac。
- dry-run 后 staging 目录 `artifacts/xmnpu/fsr402_full/tmp/1920x1080` 已清理（3.7GB 含 tar）；真机窗口会重新生成。
  阈值/预检/报告/评估新逻辑由 `test_xmnpu_p3_compare.py::test_fsr4_1080p_device_preflight_and_report` 覆盖（mock 健康/
  异常 issues、preflight 失败在 compile 前抛 `DevicePreflightError` 且零 adb 调用、`evaluate_1080p_run` 各失败模式、
  postcheck boot_id 变化、aborted preflight 报告/证据、不覆盖 `_2` 命名与 md ERROR 行）。
- 回归（最终改动后）：`test_xmnpu_p3_compare.py` 13/13 PASS（21.39s；`--quick` 10/10 3.57s）；
  `test_xmnpu_fsr402_full.py` 6/6 PASS（64x40 bits c2e8670c422a5b89、320x240 df2f33b7d7790e7f、320x240_full
  plan=2,536,626B、compile-only plan=1,350,186B）；`test_xmnpu_p3_compat.py` 5/5 PASS（含 int8 语义，8.3s）；
  QA `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（39.0s）；guard 122/122、preflight 35/35、lowering 99/99、
  compile 28/28、ir 34/34、passes 24/24、memplan 20/20、autosplit 16/16 此前均已通过（本轮仅改 `xmnpu_fsr402_full.py`
  与对应测试/notes）。

**真机执行（待 lead 批准窗口；与 P-L2a 错开串行）**：唯一命令
`tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p`（默认写独立设备报告+证据目录），
预计 wall 480–600s（输入加载约 320–380s + runner 其余 + push 1.72GB）。任何 preflight/超时/异常输出/健康异常
立即停、记录证据、离线分析，不重试、不触系统分区、不重启设备。

### 3.5 FSR4 1080p 真机失败（`midaMemoryAlloc -> 9`）与 plan 级 in 缓冲打包（`pack_in_buffers`，本地离线）

**真机首跑（2026-12-22 12:17，lead 批准窗口，仅此一次、未重试）**：
- preflight `ok=true`（root uid=0、adb `device`、MemAvailable 8,592,884kB、`/data` 空间充足、boot_id
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a`），push/解包 `tar_ok=true`，runner 以 `timeout 3600` + `flock` 执行；
  耗时 6.7s、`RUNNER_EXIT=6`、instantiate=0/62、launch=0/62、14 个输出全缺失；post_check `ok=true`、boot_id 不变、
  MemAvailable 仍可读（设备健康，无重启/无系统改动）。
- `device.log`（2,147,980B，完整保留）末行：`midaMemoryAlloc(p08_c_p08c9668__w,12288) -> 9`；成功打印
  `alloc ...` 共 **32,752 条**，`alloc=` 字节合计 **1,720,131,584B（1.720GB）**；第 32,753 次分配失败。
  分配顺序为 plan 顶层 `buf` 顺序（先 `x` 29,034,496B，再 p0_B0.. 等权重/常量/中间 buffer）。
- 证据：报告 `models/reports/p3_fsr4_1080p_device.{json,md}`；证据目录
  `models/reports/evidence/p3_fsr4_1080p_20261222_121738/`（device.log/in_list/out_list/sha256sums/report）。
  未覆盖、未修改既有报告与证据；不写 `results.json`。
- **离线根因分析（不触设备）**：失败点 1.72GB 远小于 MemAvailable 8.59GB（且 960x544 真机 1,064 次分配通过），
  因此不是总内存不足；更可能是驱动/内核的**顶层分配句柄数上限**（32,752 + runner/libxnumd 内部约 16 个
  分配 ≈ **32,768**），`midaMemoryAlloc` 返回 9 为驱动通用失败码。`libxnumd` 反汇编显示 `MemoryDriver::Alloc`
  经 ioctl（`MemoryImpl` 64B 对齐）失败即返回 9；`midaDeviceGetLimit/SetLimit` 只见 enum 0（0x1b4 偏移），
  未证实与分配计数相关。该假设待真机用更少顶层分配的计划验证（不触设备前不做驱动实验）。
- **修复方向（不改语义、不改内核/系统）**：把 plan 中 63,102 个 `buf ... in` 顶层声明改为少量大 pool 的
  `subbuf` 视图，保持 buffer 名、逻辑大小、字节地址、in_list/out_list、node/edge 全部不变；本轮只做本地实现与
  离线验证，真机验证需 lead 再次批准窗口。

**实现**：`tools/xmnpu_memplan.py::pack_in_buffers(comp, pool_bytes=32*1024*1024, align=4096, exclude=(), apply=False, pool_prefix="__inpool", include_members=False)`：
- 所有顶层 `buf ... in`（`exclude`/零大小除外）按 best-fit-decreasing 装入 32MB 池（单项超过池则按
  `align_up(size, align)` 独占池），池声明为 `buf __inpoolN <size> zero` 并插在第一条 `buf/subbuf/node/edge`
  行之前；原 `buf NAME SIZE in` 行原位替换为 `subbuf NAME __inpoolN OFF SIZE`；其余行、注释、node/edge、原
  subbuf 逐字节保留；`comp["bufs"]`（hex init 数据，供 staging/`EC.emit_in_files`）**不变**，只改
  `comp["plan"]`（`apply=True` 时）并写 `comp["pack_in_buffers"]`。
- 写回前 `_verify_packed_plan` 做独立校验：名字/大小保留、行序与逐行期望一致、池先于别名声明、别名对齐/不重叠/
  在池范围内、runner-mock（按 subbuf 解析 root+offset，模拟 pool 零分配 + 按 hex in-file 写入 alias + 回读逐字节
  比对）。任何错误抛 `E_PACK_VERIFY`/`E_PACK_ARG`/`E_PACK_INTERNAL`（`MemPlanError`）；无候选时 no-op。
- `PackInResult` 关键字段：`packed_bufs/in_bufs/in_bytes/packed_bytes/excluded_bufs/excluded/pools[]/
  pool_count/pool_bytes_total/slack_bytes/internal_align_pad_bytes/tail_pad_bytes/top_level_bufs_before/after/
  subbufs_before/after/aliases/plan_bytes_before/after/plan_sha256_before/after/verification/warnings`。
- `tools/xmnpu_fsr402_full.py` opt-in 开关（默认 off，不改 plan sha/默认行为）：
  `--compile-only --shape 1920x1080 --pack-in-buffers [--pool-bytes N] [--pack-align N]`、
  `evaluate_compile_only(..., pack_in_buffers=False, pack_pool_bytes=32MB, pack_align=4096)`、
  `verify_device(..., pack_in_buffers=False, pack_pool_bytes=..., pack_align=...)`、
  `run_device_verify_1080p(..., pack_in_buffers=False, ...)`；report 增 `plan_bytes_packed`、`pack_in`、`pack_s`；
  默认关闭时 report 键与 plan 字节不变。`--stage-only`/`--device-verify-1080p` 透传该开关。

**1080p 打包实测（`/tmp/kc_p3_run/pack1080/`，base 1080p arena plan）**：
- 输入：plan 116,545,542B、sha256 `1eb6280deccfc3a39daf4165bd84c991c86540fcef391cc541ed242392a81bb8`；
  顶层 buf 64,516（63,102 in + 1,414 非 in）、subbuf 289,076、节点 185,541、edge 537,496。
- 输出：63,102 in 全打包 → **55 池**（54×33,554,432B + 1×29,442,048B，pool 总 1,841,381,376B），
  顶层 buf **64,516 → 1,469**（1,414 非 in + 55 池）、subbuf 289,076 → 352,178、节点/edge 不变；
  plan 116,545,542 → **117,788,392B**（+1,242,850B，+1.07%），sha256
  `acd5a830d6a3a734d416dee5d56f8c8d5a67ce67fbade8675bad312a60f009b5`；
  slack 118,736,432B（内部对齐 padding 118,688,944B + 池尾 padding 47,488B）；
  plan 顶层 buf 总字节 2,056,097,616 → **2,174,834,048B（+118.7MB，+5.8%，约 2.175GB）**（仍远小于
  MemAvailable 8.59GB）；预期 `midaMemoryAlloc` 次数 64,516 → 1,469（-97.7%，远低于失败点 32,753）。
- 本地校验：runner-mock 模拟写/回读 63,102 个 hex in-file 共 1,722,644,944B 逐字节一致；
  `_verify_packed_plan` ok；`xmnpu_guard.validate_plan(path, strict=True, waiver=True, elf_root=...)` → `ok=true`、
  errors=0、warnings=1（既有 `PLAN_LARGE_INSTANTIATE` 185,541 节点 >4096 的 runner 分段提示，非阻塞）、
  waived=2,661（patched ELF sha 与既有基线一致）；`xmnpu_preflight --allow-waiver` → `ok=true`、
  counts `{targets:1, plans:1, elfs:13, missing:0, errors:0, warnings:1, waived:2661}`；
  自动分段 `segs=62`（`--split-nodes 3000 --no-inspect`）不变。
- 耗时：pack 18.63s（含对 1.72GB hex 的全量模拟；不含模拟的纯改写应更快）；1080p compile-only 全流程 47.07s
  （此前 26.7s）；guard 单独 30.09s。pack 是编译期一次性开销，不影响 runner。

**本地测试与兼容**（`tools/test_xmnpu_memplan.py` 新增 3 项，`tools/test_xmnpu_p3_compare.py` 新增 1 项）：
- `test_pack_in_buffers_synthetic_basic`：装箱/对齐/padding 数值（b@0 200B、a@256 100B、内部 56B + 尾部
  28B、slack 84B）、池先声明、原行序逐字节保留、验证器 5 项检查、确定性、`apply` 语义、`comp["bufs"]` 不变。
- `test_pack_in_buffers_exclude_errors_tamper`：`exclude`、零大小 in 排除+警告、bytes plan、无 in buffer no-op、
  `E_PACK_ARG`/`E_MEM_PARSE`、既有 subbuf 的 parent 是 in buffer（`x`/`xs` 经 alias 解析）、篡改检测
  （改 node 行 / 改 alias 偏移 / hex 超长）。
- `test_pack_in_buffers_real_model_guard_preflight`：`super_resolution` 真实 compile → pack → 写 packed plan →
  `E2E.parse_plan`/`materialize_elfs`/`run_guard_preflight` 全通过、`comp["bufs"]` 不变。
- `test_fsr4_full_pack_in_buffers_optin`（compare quick）：64x40 `evaluate_compile_only` 默认不含 `pack_in`；
  opt-in 后 `pack_in.ok/applied`、`plan_bytes_packed == plan_bytes_after`、plan_buf_lines 909→40（pooll 4MB 配置）、
  `plan_nodes/edges` 不变、分段不变。
- `tools/test_xmnpu_memplan.py` **23/23 PASS（34.98s）**；`test_xmnpu_p3_compare.py` 完整/quick 及全量回归见 §3.2。

**限制/风险与设备前核对**：
- 未做真机验证；不能 100% 断定 32,752 是确切上限（可能略多/略少），但新增计划顶层分配仅 1,469，余量约 22×；
  `pool_bytes` 32MB 小于 1080p 原有 `__arena0` 84MB/单输出 33MB，单次 32MB 分配已有先例（960x544 通过）。
- plan 文本 +1.2MB、总分配字节 +118.7MB（约 +5.8%）；`--pack-align 64` 可把对齐 padding 从 ~118.7MB 降到
  约 ~2–3MB，但 64B 对齐在 1080p 未真机验证（既有 289,076 个 subbuf 中 93% 为 64 对齐、99.9% 为 16 对齐），
  真机首选默认 4096 保守值；`--pool-bytes` 可调（64MB → 约 28 池，更少顶层分配、slack 略增）。
- `comp["bufs"]` 未改，staging 的 63,102 `.bin` in-file、in_list、tar（1.82GB）不变；runner 的 subbuf alias
  使用 parent `mem/cpu/va + off`，in_list 按 alias 名写 `write_buf(name,0,data)` 已核对 `xmnpu_kgraph_run.cpp`。
  若后续真机仍失败（例如内核对 pool 分配/句柄另有约束），按失败点/返回码离线分析，不盲目重试。
- 下一次真机验证（**需 lead 再次批准窗口**）：`tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py
  --device-verify-1080p --pack-in-buffers`；仍写独立报告（已有报告自动 `_2` 不覆盖），preflight/超时/异常输出
  立即停、保留证据、不重试；预期 wall 约 480–600s（runner 输入加载占主）。

**复现命令（已固定）**：
```bash
# 单测（含 pack_in 3 项 + 原 20 项，共 23 项）
tools/mlvenv/bin/python tools/test_xmnpu_memplan.py
# 1080p 打包统计 + 模拟验证（零设备；输出 /tmp/kc_p3_run/pack1080/）
python tools/mlvenv/bin/python /tmp/kc_p3_run/pack1080.py   # 见 /tmp 脚本（load_case 1920x1080 → compile_graph → pack_arena → pack_in_buffers）
# guard（传路径，传文本会 GUARD_IO_ERROR）
tools/mlvenv/bin/python - <<'PY'
import sys, os, json
sys.path[:0]=["tools","tools/fsr4"]
import xmnpu_guard as G
rep=G.validate_plan("/tmp/kc_p3_run/pack1080/plan_packed.xkg", strict=True, waiver=True, elf_root="/tmp/kc_p3_run/pack1080/elfs")
print(rep.to_dict()["ok"])
PY
tools/mlvenv/bin/python tools/xmnpu_preflight.py --allow-waiver --elf-root /tmp/kc_p3_run/pack1080/elfs \
  --json-out /tmp/kc_p3_run/pack1080/preflight.json /tmp/kc_p3_run/pack1080/plan_packed.xkg
# full.py opt-in（不写 artifacts/offline_stats 的本地评估）
tools/mlvenv/bin/python - <<'PY'
import sys; sys.path[:0]=["tools","tools/fsr4"]
import xmnpu_fsr402_full as F, json
r=F.evaluate_compile_only("1920x1080", verbose=True, include_segmentation=True,
                          pack_in_buffers=True, pack_pool_bytes=32*1024*1024, pack_align=4096)
print(r["pack_in"]["pool_count"], r["plan_buf_lines"], r["plan_bytes_packed"])
PY
# 真机验证（仅 lead 批准窗口后）：
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p --pack-in-buffers
```

### 3.6 FSR4 1080p 真机首跑（62 段成功但逐位失配）与 row-chunk 同名碰撞根因修复（task-94，2026-12-22）

- **真机首跑**（lead 批准窗口，13:01，唯一命令 `tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p --pack-in-buffers`）：
  preflight ok、pack_in 55 pools / in 63,102 打包、auto-split **62 段**（`--split-nodes 3000 --no-inspect`）、runner
  **RUNNER_EXIT=0**、launch 62/62、141.0s、device log 无错误、post_check ok（boot_id 不变、内存 8.98GB 可用）；
  失败点只在输出大小：runner 按 `buf` 声明写出（每个输出 = 期望 + 4096B 零尾），与旧 strict 比较器
  `len==ref.nbytes` 冲突。**+4096 零尾是既有约定，不是 bug**；但离线按 `raw[:ref.nbytes]` 比较发现 pass0 0 mismatch、
  pass1..13 有真实逐位失配（局部行带，见 §3.5/`notes/xmnpu-fsr402-full-chain.md` §11）：p1 65,054/8,294,400（rows 510–514）、
  p13 1,702,592/16,588,800（rows 10–19 与 972–1075）、p12 440,893（487–536）等。
- **根因**：row-chunk 展开时 `GraphBuilder` 按 `tag=pXXc{r0}` + 递增 counter 生成名字，`p04c11`+67 与 `p04c116`+7
  同名 `p04_n_p04c1167`；1080p IR 中 147 个 out 被多个不同 op 写（`p01_n_p01c1053` 同时是 dense_f16_f32 与
  dense_s8_f32、`p01_q_p01c5105` 两次 stock_quant、`p01_out` 多次 copy2d 等）。同名写破坏行块依赖，直接造成
  510–514 等行带错误；960x544 也有 4 组同源碰撞（`p04/p05/p10/p11_n_pXXc1167`），旧通过是分段顺序侥幸。
- **修复**（`xmnpu_fsr402_body_e2e.py`）：跨 chunk 共享 `used_names` 注册表；仅对后出现冲突名追加 `_r{r0}`
  后缀；`_generated` 放行内部 helper 刚生成的名字；`node`/`add_input_bytes` 显式名与已有名重复时报错；新增
  `BE.validate_unique_ir_names(ir, allow_multi_out=("copy2d","gather"))` 并在 chunked builders、`build_full_ir`、
  `build_full_ir_chunked`、`EC.build_pass_ir` 接入。**全部碰撞统一修，不留 legacy 开关**（lead 裁决）；无碰撞 shape
  （64x40/320x240/480x360/640x480）plan sha 全部不变。
- **+4096 严格比较器**（`xmnpu_fsr402_full.py`）：`compare_strict_output()` 要求 `len==declared`（=`comp["bufs"][out]["size"]`）、
  `declared∈{ref.nbytes, ref.nbytes+4096}`、tail 全 0，前缀逐位比；`verify_device` strict 分支改用。
- **本地验证**：1080p 单 pass local interpret 对 golden：p1 0/8,294,400（fnv `e8e425d33c349864`）、p12 0/8,294,400
  （`0a84cced6eac4c13`）、p13 0/16,588,800（`ad0c7e93c2120c73`）；960x544 新 plan 全图 local 14/14 0 mismatch、
  final bits `56eff91651b3122a`；`test_xmnpu_fsr402_chunks.py` 5/5，`--full` 6/6；其余回归见 §3.2 表。
- **新 plan**：960x544 unpacked sha `7918597084612c9183006a28e1561826a34ed21124dd582a75c0482970da1b29`（22,010,377B，
  已覆盖 `artifacts/xmnpu/fsr402_full/tmp/960x544/plan.xkg`），packed sha `1952a35b…`（22,262,534B，14 pools，
  12 段）；1080p unpacked sha `d446249a0f81e809f08cd78baaedee05b78c76c353c0f96a99eb7d4aa9ba8a1b`（117,161,980B），
  packed 新 sha **`c1d510984daac1e20a62c23a33e9578089d7a7d8bb0d30e075cd97d0e36363bc`**（118,404,990B，63,110 in → 55 pools
  总 1,841,414,144B，top buf 64,524→1,469，subbuf 289,276→352,386，plan +1,242,850B，slack 118,736,432B，**62 段**；
  guard ok / preflight ok；已覆盖 `artifacts/xmnpu/fsr402_full/tmp/1920x1080/plan.xkg`）。统计归档
  `artifacts/xmnpu/fsr402_full/p3_1080p_namedfix_stats.json`、`p3_960x544_namedfix_stats.json`。
- **真机复测 PASS（2026-12-22 14:13–14:22，lead 批准窗口，串行）**：
  - 阶段 1 `--verify --shape 960x544`：新 plan sha `79185970…`（22,010,377B）、12 段、`RUNNER_EXIT=0`、
    instantiate 8,501.9ms、launch 2,371.1ms、device 88.9s、**14/14 device==host==ref 0 mismatch**、all_zero=True；
    结果在 `artifacts/xmnpu/fsr402_full/results.json['960x544']` 与 `tmp/960x544/device.log`。
  - 阶段 2 `--device-verify-1080p --pack-in-buffers`：新 packed plan sha `c1d51098…`（118,404,990B）、pack_in 55 pools/
    63,110 in、**62 段**（`--split-nodes 3000 --no-inspect`，timeout 3600）、`RUNNER_EXIT=0`、launch 62/62、
    instantiate 25,082.5ms、launch 10,991.1ms、device **167.9s**、**14/14 输出逐位 0 mismatch**（bytes_mismatch=0、
    maxabs=0、fnv==ref）、14 个输出 `declared==ref+4096` 且 `tail_zero=True`/size_ok=True（strict 比较器全通过）、
    all_zero=True；preflight ok（root uid=0、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime 383,187.84s、
    MemAvailable 8.97GB、/data free 182GB、devlock 存在）、post_check ok（boot_id 不变、uptime +324s、MemAvailable 9.15GB）；
    **status=pass/ok=True/abort_reason=None**。报告 `models/reports/p3_fsr4_1080p_device_3.{json,md}`，证据
    `models/reports/evidence/p3_fsr4_1080p_20261222_141654/`（device.log 71.7MB、in_list 2.5MB、out_list、
    sha256sums、report；旧失败报告 `_2` 保留未覆盖）。
  - 完整数据见 `notes/xmnpu-fsr402-full-chain.md` §11.5；kc-ir 已只读复核新 plan sha/stats 无异议。

### 3.7 regions 区域级内存复用、pack_in_buffers 与 IO/常驻优化（task-96，2026-12-22，本地/离线）

#### 3.7.1 regions：区域级写覆盖证明（opt-in `--memplan-regions`）

- **入口**：`MP.plan_memory(comp, apply=True, regions=True)`、`compile_model(..., memplan_regions=True)`、
  CLI `--memplan-regions`（与 `--memplan` 互斥优先级：regions 隐含 memplan；默认 False，**不改默认 plan sha/默认行为**）。
- **原理**：默认 memplan 只复用 temp（无外部别名、单生产者、先写后读）；regions 在 plan 节点序上对每个
  buffer 做**区域级写覆盖证明**（按 4KiB 对齐块/字节区间，证明旧活跃区间内每一字节在新生产者写之前已被覆盖、
  且所有读取落在合法版本），从而把原先保守 pin 的 `existing_subbuf_parent`（已有 `subbuf` 的 parent 整体进 arena，
  原 `subbuf child parent off size` 保留为嵌套 subbuf）、`multi_producer`、`zero_written` 解锁进 arena；
  无法证明的情形（self-ref/inplace、未知引用、非对齐/不可判定读写）**fail-closed 回退**原 pin 并记录
  `fallback_reason`（统计在 `memplan_regions` 结果中）。
- **顺序/复用边**：arena 槽位复用追加强边 `edge <prev_user> <new_producer>`（每个前序 user 一条）；
  regions 因嵌套 subbuf/多生产者额外加入 order edges（`order_edges_added`）与 reuse edges
  （`reuse_edges_added`），均写回 plan 文本，不改节点文本/节点参数。
- **runner/guard 兼容**：嵌套 subbuf 的 parent 在 arena 内，runner 的 alias 解析为 `va=cpu+off`（支持多层），
  guard 允许 parent 声明在子 subbuf 之前且落在 parent 范围内；`_verify_rewritten_plan` 独立重解析校验引用/边界/重叠。
- **15 个 M1 模型离线基线**（`regions_survey.json`；top-level `buf` 字节；`plan 文本` 为 def→regions）：

| 模型 | 原始 top buf MB | memplan MB (%) | regions MB (%) | plan 文本 def→regions MB | edge 行 原→regions | order/reuse edges | proven MB / unproven buf |
|---|---:|---:|---:|---:|---:|---:|---:|
| candy | 1142.0 | 841.8 (-26.3%) | 99.7 (-91.3%) | 11.17→12.89 | 26,861→78,020 | 1,502 / 49,657 | 994.6 / 136 |
| mosaic | 1142.0 | 841.8 (-26.3%) | 99.7 (-91.3%) | 11.17→12.89 | 26,861→78,020 | 1,502 / 49,657 | 994.6 / 136 |
| googlenet | 761.1 | 158.0 (-79.2%) | 69.2 (-90.9%) | 3.24→3.80 | 6,358→22,634 | 326 / 15,950 | 716.4 / 31 |
| inceptionv1 | 730.8 | 151.1 (-79.3%) | 67.3 (-90.8%) | 3.06→3.55 | 6,067→20,712 | 356 / 14,289 | 682.6 / 61 |
| densenet121 | 677.5 | 392.4 (-42.1%) | 223.0 (-67.1%) | 4.45→5.14 | 8,450→29,202 | 120 / 20,632 | 423.2 / 139 |
| efficientnet_lite4 | 520.4 | 422.0 (-18.9%) | 197.2 (-62.1%) | 31.62→35.17 | 43,580→138,766 | 3,667 / 91,519 | 326.4 / 1,247 |
| tinyyolov2 | 257.8 | 167.3 (-35.1%) | 115.2 (-55.3%) | 7.85→8.75 | 16,714→48,508 | 4,360 / 27,434 | 162.8 / 14 |
| mobilenetv2 | 257.0 | 221.0 (-14.0%) | 132.8 (-48.3%) | 7.07→7.75 | 13,179→34,243 | 1,271 / 19,793 | 128.3 / 31 |
| resnet18_v2 | 158.8 | 108.7 (-31.6%) | 63.5 (-60.0%) | 2.27→2.48 | 3,772→9,372 | 162 / 5,438 | 95.1 / 44 |
| super_resolution | 145.2 | 125.1 (-13.8%) | 41.4 (-71.5%) | 3.24→3.65 | 7,286→18,596 | 4 / 11,306 | 106.9 / 6 |
| squeezenet11 | 96.7 | 57.6 (-40.4%) | 19.9 (-79.4%) | 1.45→1.63 | 2,570→7,965 | 39 / 5,356 | 83.5 / 14 |
| ultraface_rfb320 | 88.6 | 67.9 (-23.3%) | 28.6 (-67.7%) | 1.00→1.15 | 2,301→6,896 | 42 / 4,553 | 59.7 / 36 |
| shufflenetv2 | 72.9 | 62.8 (-13.9%) | 28.2 (-61.4%) | 2.91→3.33 | 10,461→23,266 | 39 / 12,766 | 48.3 / 19 |
| emotion_ferplus | 41.8 | 33.4 (-20.2%) | 24.8 (-40.6%) | 0.64→0.68 | 1,060→2,437 | 35 / 1,342 | 17.2 / 17 |
| mnist | 0.7 | 0.4 (-45.8%) | 0.3 (-57.0%) | 0.03→0.03 | 59→138 | 0 / 79 | 0.5 / 2 |
| **合计** | **6093.2** | **3651.4 (-40.1%, 1.67×)** | **1210.8 (-80.1%, 5.03×)** | **91.2→102.9 (+12.8%)** | — | — | — |

- **本地 e2e 逐位**（`reg_e2e_all.json`，15/15）：base 与 regions 两种 plan 均 golden+compile+io_contract+local+elfs+guard+staging 全 ok；
  **bitwise_equal=True 15/15、compare_pass 全 true、无 blocker、device_ran=False**（candy 18.6s、densenet121 16.1s、
  efficientnet_lite4 43.9s、tinyyolov2 20.0s、mobilenetv2 13.7s、googlenet 9.5s、mnist 0.9s 等，合计约 180s）。
- **代价/限制**：plan 文本 +12.8%（91.2→102.9MB），edge 行数显著增长（平均约 3.1×，candy 2.9×、efficientnet 3.2×），
  runtime 依赖边增多；unproven buffer（efficientnet 1,247、densenet 139、candy 136 等）仍 pin 在 top-level。
  regions 仅 opt-in；真机抽验已于 2026-12-22 16:26 执行：mnist PASS、mobilenetv2 FAIL → fail-stop、densenet121 未跑
  （§3.7.4；**默认关闭、实验性、不纳入 bench**）。

#### 3.7.2 `pack_in_buffers`（把 `buf ... in` 常量并入零池）

- **API**：`MP.pack_in_buffers(comp, pool_bytes=32*1024*1024, align=4096, apply=True, include_members=False)`；
  把 plan 中所有 `buf NAME SIZE in`（`comp["bufs"][NAME]["init"]` 为 `hex:` 的只读权重/常量）按大小降序装入
  `buf __inpoolN <size> zero`（每池 ≤ pool_bytes，成员偏移按 align 对齐）+ `subbuf NAME __inpoolN OFF SIZE` 别名，
  池定义置于所有 node/edge 前；返回 `PackInResult`（packed_bufs/in_bufs/pool_count/pools/top_level_bufs_before/after/
  subbufs_before/after/plan_bytes_before/after/slack_bytes/alignment_slack_bytes/internal_align_pad_bytes/tail_pad_bytes/verify，
  `to_dict()` 不含 members，`include_members=True` 时每 pool 带 `members=[{name,off,size}]` 供 staging 拆文件）。
- **校验**：成员不重叠/不越界、所有 `in` hex buf 被覆盖、空池/超大单 buf 回退 top-level、apply 后 `_verify_rewritten_plan`
  独立重解析；不改 `comp["bufs"]`/节点文本/默认编译输出（opt-in，由 `xmnpu_fsr402_full.py --pack-in-buffers` 调用）。
- **实测**：1080p `pack_in_buffers` 63,110 in → 55 pools / 1,841,414,144B，plan 117,161,980→118,404,990B，
  top buf 64,524→1,469，subbuf 289,276→352,386；960x544 12,871→14 pools / 442,671,104B，plan 22,010,377→22,262,534B。
  `pack_in` 测试在 `tools/test_xmnpu_memplan.py`（3 项）与 `tools/test_xmnpu_p3_compare.py`（64x40 逐成员对照 `EC.emit_in_files`）。

#### 3.7.3 IO 加载/回传优化（`xmnpu_fsr402_full.py`，opt-in）与 `--batch` 常驻 runner

- **`--pool-in-files`**（隐含 `--pack-in-buffers`）：staging 不再逐个写 63,110 个 `in_<name>.hex`，而是按 pool 成员
  写 55 个 `<pool>.bin`（长度=pool size），`in_list` 仅 55 行（每个池文件一份 hex 内容，runner 按池 buf 名加载）；
  1080p `hex_files/in_list_entries` 63,110→55（文件数 1,150×、in_list 2.5MB→~1KB），plan 118,404,990B（sha c1d51098…），
  `pool_bytes_verified=True`。`emit_pool_in_files(comp, pack_res, d)` 逐成员写偏移、校验覆盖/重叠/越界。
- **`--io-cache`**：按 payload sha256 去重 staging 文件到设备 `/data/local/tmp/fsr4_npu/io_cache/<sha>.bin`，
  主机侧 `_cache_plan`/`_prepare_device_cache`：只上传设备缺失（大小不符也重传）的 unique payload（tar 打包→push→
  `su -c 'cd cache && tar -xf ...'` 单引号脚本→校验大小），再列设备 cache 生成 `in_list` 指向 cache 文件；设备 free-space 预检；
  tar/校验失败自动回退 legacy 并记录 `cache_fallback`。**去重量化**：1080p 未打包 63,110 文件/1,722,677,712B →
  唯一 446 文件/72,749,544B（**141.5× 文件、23.68× 字节**，重复 62,664 个/1,649,928,168B，sha256 去重 5.93s）；
  960x544 12,871 文件/420,908,832B → 唯一 412/59,543,872B（31.24×/7.07×，去重 1.41s）。即二次/重复运行上传从
  1.72GB 降到 72.7MB（1080）/420.9MB→59.5MB（960），首次也只传 unique。
- **`--pull-tar`**：设备端 `tar -cf outputs.tar out_pNN.bin`→一次 adb pull→主机 `_extract_output_tar` 解包（14 文件→1 tar），
  失败回退逐文件并记录 `pull_fallback_reason`；输出仍按 `out_pNN.bin` 名写入 staging/结果，不改 strict 比较器语义。
- **`--batch FILE`（runner）**：`tools/npu/src/xmnpu_kgraph_run.cpp` 新增 batch 模式：单次 `rt_init`/单 `Rt`，逐 job
  （`plan= in_list= out_list= elf_dir= [split_nodes=N] [no_inspect=0|1] [iters=N]`，路径不含空格）保留已加载模块缓存
  （`keep_mods=true`，job 间释放 buffer），输出 `BATCH_JOB_OK N`/`BATCH_JOB_FAIL N rc=`/`BATCH_DONE jobs=N`，fail-stop；
  `run_plan_on(Rt&, plan_path, gopts, out_files, dumps, keep_mods)` 复用同一 `Rt`，in-file 路径→字节缓存避免重复读同一池文件；
  单 job 输出/行为与单次 `run_plan` 一致（默认非 batch 路径不变）。已用 NDK 交叉编译为 aarch64（179,896B），
  2026-12-22 16:21 真机 64x40 最小冒烟 PASS（3 jobs 单 Rt、`BATCH_JOB_OK 0/1/2`、`BATCH_DONE jobs=3`、job2 warm 1.0s vs
  cold 3.5s、输出与逐次运行逐位一致；报告 `models/reports/p3_batch_64x40_smoke.json`）。
- **测试**：`tools/test_xmnpu_p3_compare.py` 新增 `test_fsr4_pool_in_files_and_cache_helpers`、
  `test_fsr4_stage_only_io_flags` 与 IO A/B 后补的 `test_fsr4_cache_shell_quoting`；现 **17/17 PASS（23.94s）**；
  `tools/test_xmnpu_memplan.py` **36/36**；
  64x40 stage-only pool：packed 855/855 pools=1、top buf 871→17、subbuf 2,640→3,495、bytes 1,304,957→1,320,350；
  1080 stage-only pool+io_cache+pull_tar：`hex_files=in_list_entries=55`、`pool_bytes_verified=True`、`device_access=False`。
- **风险/回滚**：全部开关默认 False（默认命令/plan sha/输出逐字节不变）；pool/io-cache/pull-tar 任一失败回退 legacy
  （pool 由 stage-only/emit 校验，cache/pull 有 fallback 字段）；`--batch` 是新 runner 模式，默认路径未改，
  真机前先在窗口内做最小 64x40 batch 冒烟（或由 lead 决定）。回滚：去掉对应 CLI flag 即回到已真机验证的旧路径；
  runner 源码可用 `git diff` 回退并重编。

#### 3.7.4 regions 真机抽验 FAIL（2026-12-22 16:26，lead 批准窗口；**默认关闭、实验性、不纳入 bench**）

- **结论**：`--memplan-regions` 仍为 **opt-in 实验特性**，**真机抽验 FAIL**，**不纳入 P3 bench 与 M3 结论**；
  默认 `--memplan`/默认编译不受影响。按 lead 指示已停止 regions 真机尝试（不重试），根因离线分析后置另排。
- **窗口记录**（`models/reports/p3_regions_spotcheck.json`、证据 `models/reports/evidence/p3_regions_20261222_162653/`）：
  - mnist（tile_backend off）：base PASS（plan sha `5c650c47…`、run 0.127s、max_abs 0.00485、fail 0）vs
    regions PASS（plan sha `b0f23b11…`、run 0.138s、fail 0），输出逐位一致 `bitwise_equal=True`。
  - mobilenetv2（off）：base PASS（plan sha `04a6102f…`、run 6.286s、push 13.17s/416 steps、max_abs 0.0404、fail 0）；
    **regions FAIL**（plan sha `6e88642a…`、run 5.09s、push 12.07s/393 steps、`fail_count=431/1000`、
    `max_abs=0.3743`、`device output mismatch vs golden`）。fail-stop 后 densenet121 未执行。
  - 健康：preflight/postcheck 均 ok，`boot_id 26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变，MemAvailable 9.10→8.92GB，
    无残留 runner 进程；失败后未重试。
- **离线根因证据（已定位，修复尚未落盘）**：regions 的写覆盖证明只按 buffer 视图大小 `[off, off+size)` 认定写，
  未按 kernel 实际几何建模部分写；conv 读取带 padding 的 `s_cwidth_*` 全 payload（如 mobilenetv2 `s_cwidth_573`
  43,008B），而 copy2d 只写每行 1,344/1,536 列（每行 2 列 pad 未写）。默认/base 中该 buffer 是 top-level `zero`
  初始化，未写字节保持 0；regions 把它放进复用 arena 后，未写 pad 字节残留前一个成员的数据，conv 读入错误。
  离线扫描 mobilenetv2 regions plan 发现 4 个此类根（`s_cwidth_573/582/591` 各 5,376B 间隙、`s_cwidth_510` 1,024B）；
  base plan 无此问题。修复方向：在 memplan 中按 kernel 几何建模读写区间（TMA/copy2d/conv/asm_param/gather/dense 等），
  对「首次读取早于严格更早写覆盖」的 init-dependent buffer：zero-init 候选强制 `needs_fresh`（从 arena 末尾 bump，
  利用 arena 初始零），非 zero-init 候选回退 pin；该修复与 15 模型离线 e2e 验证待后续任务排期。
- **复现**：`/tmp/kc_p3_run/dev_window_regions.py`（只读 preflight/postcheck + 持锁 `run_case(mode="device", timeout=150)`）。

#### 3.7.5 IO A/B 真机结果（2026-12-22 17:40–18:07，lead 批准窗口）

- **报告**：`models/reports/p3_fsr4_io_bench.json`（schema `xmnpu.p3.fsr4_io_bench.v1`、status pass、ok=true、
  abort_reason=null、health_post ok；960x544/1920x1080 × legacy/opt_cold/opt_warm 全 PASS，14/14 逐位 0 mismatch，
  `outputs_equal=true`、all_zero=true；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变）。两阶段合并：
  legacy 来自 17:40 运行，opt_cold/opt_warm 来自 17:58 修复 shell 引号后的重跑；首轮 cache 回退报告归档于
  `models/reports/evidence/p3_fsr4_io_bench_20261222_174059/report_cachefallback.json`，opt 重跑归档于
  `models/reports/evidence/p3_fsr4_io_bench_20261222_175847/report_opt_rerun.json`。
- **数字（wall/stage/runner/pull s）**：
  - 960x544：legacy 46.7/10.270/22.584/0.714（上传 441,169,920B，12,871 hex 文件）；opt_cold 45.2/12.203/18.839/0.589
    （cache 上传 442,671,104B，14 pools）；opt_warm **36.7/4.689/18.106/0.621**（上传 0，cache 复用 14/14）。
  - 1920x1080：legacy 260.7/42.902/145.110/1.788（上传 1,823,272,960B，63,110 hex 文件）；opt_cold 226.9/47.865/105.068/1.807
    （cache 上传 1,841,414,144B，55 pools）；opt_warm **196.2/19.162/103.987/1.779**（上传 0，复用 55/55）。
  - opt_warm vs legacy：wall -21.4%（960）/-24.7%（1080）；stage -54.3%/-55.3%；runner -19.8%/-28.3%；
    instantiate/launch 不变（960 4.2–4.4s/2.36–2.37s；1080 25.45–25.63s/10.98–11.02s）；pull 基本持平（输出 25.6MB/101.7MB 主导）。
  - opt_cold vs legacy：wall -3.2%/-13.0%；cold stage 略高（+18.8%/+11.6%，pool 载荷多 ~6.9% 对齐 slack 且只上传一次）。
- **关键修复**：首轮 opt cold/warm 因 `su -c "..."` 双引号在设备外层 shell 提前展开 `$?`/`$rc`/`$f`，出现
  `CACHE_TAR_RC=` 与空目录列表，cache 回退 legacy（首轮 opt 数值被重跑取代）；已改单引号 `su -c '...'` 脚本并加
  单测 `test_fsr4_cache_shell_quoting`（p3_compare 17/17 PASS）。
- **限制/后续**：opt_warm 1080p stage 仍 19.2s（plan ELF 推送 + cache 列目录），可后续做 plan/ELF 缓存；`--batch` 未纳入
  本次 960/1080p A/B（单 plan 每 shape 仅 1 job，多 plan/多轮窗口才显收益；64x40 冒烟已 PASS）。详见
  `notes/xmnpu-p3-bench.md` §2.1/§3.3。

### 3.8 写覆盖证明修复（精确 kernel 读写几何 + fail-closed）与默认 memplan 4.11×（task-104，2026-12-22）

- **结论**：修复 §3.7.4 根因后，`--memplan`（默认 memplan 路径）的写覆盖证明**始终开启**并按每 kernel 精确读写几何验证；
  15 个 M1 模型 top-level `buf` 总量 **6093.2 → 1482.3 MB（-75.7%，4.11×）**（task-96 时点默认 3651.4 MB/1.67×；
  旧实验 regions 1210.8 MB/5.03× 但真机 FAIL，已由本实现取代）。`--memplan-regions` 保留为**兼容别名**（隐含
  `--memplan`，产出同一 plan）；不开启 `--memplan` 时默认 plan/行为完全不变（冻结 sha 见 `models/reports/p3_plan_manifest.json`）。
  15/15 模型 base vs 新默认 memplan 本地 e2e 逐位一致、全部回归通过；**真机抽验（mnist/mobilenetv2/densenet121）已通过
  6/6 device 运行（§3.8.1，`models/reports/p3_memplan_spotcheck_2.json`）**。
- **根因**（§3.7.4）：旧证明只按 buffer 视图大小 `[off, off+size)` 认定写；copy2d 行内只写 `W*C`（每行 2 列 pad 未写），
  conv 读带 pad 的全 payload；gather 写 payload 但后续 TMA 读含 `+4096` slack 的 box；arena 复用把旧数据留给未写字节。
- **精确几何模型**（`tools/xmnpu_memplan.py` `_node_geometry` / `_geom_tma_ivs`；未识别或不可证明 → fail-closed 回退
  “读全部引用视图、不写”）：
  - **TMA3 系列**（`DemoAddKernel*`/`tile_*`/`ElemAffineF32Kernel_*`/`DenseF16ToF32Kernel`/`DenseF32ToF16Kernel`/
    `Fp8QuantF32Kernel`/`Fp8DequantF16Kernel`/`TileClipF16Kernel`/`TileAddBcastF16Kernel`/`TileMulBcastF16Kernel`/
    `PhaseDeintF16_*`/`PhaseIntF16_*`/`ExactConv_*`）：要求 3 个 TMA 描述符 gid=[0,1,2]（0/1 读、2 写）；
    3D box `d0=stride(elems), d1=rows, d2=outer`，`p3` 为 box；`box0==d0` → 连续 `[0, d0*d1*d2*es)`；
    `box1==box2==1` → 每行 `[r*stride, r*stride+box0*es)`；否则 fail-closed `tma_geometry`。
  - **`convSplitHW`**：VA5 blob 角色字节 `0x1a/0x19`=输入读、`0x3a/0x39`=权重读、`0x7b`=SDP 读、`0x5a/0x59`=输出写；
    dims 在 `0x1a` 起 3×u16（输入 `(C,Wp,Hp)`、权重 `(Kp,C,Hp)`、输出 `(OC,OW,OH)`），extent=`d0*d1*d2*es` 必须
    ≤ 视图 size；无写 → fail-closed `conv_blob`。
  - **`gather*TmaSt`**：1 TMA + 2 VA + 8 u32（`outer,inner,K,D,inner,K,1,1`）；校验 `p2=(inner,K,outer)`、
    `p3=(inner,K,…)`；out=`outer*K*inner*es`、data=`outer*D*inner*es`、idx=`4*K`。
  - **`Quant_In*_Gen`**：2 TMA（gid1 读、gid2 写，几何同 box 规则）+ 2 VA 全视图读。
  - **asm ABI 内核**（`copyKernel`/`zeroKernel`/`fill*`/`notU8` 1B；`absF16` 2B；`absF32`/`negF32`/`fmaF32`/
    `scaleF32U64`/`clampFmaF32`/`f32_to_s32`/`s32_to_f32`/`clamp_s32`/`f32ToF16`/`f16ToF32`/`f32ToS32`/`s32ToF32`/
    `f32ToU32`/`u32ToF32`/`s8ToF32`/`u8ToF32` 4B）：`ptr:out ptr:in u64:len` → 读 `[0, n*es)`、写 `[0, n*es)`；
    `quant_u8`/`quant_i8` 为稀疏写每行 1B（偏移 `4*i`，n 行，`4*n ≤ out size`）。
- **证明与策略**：每个候选 buffer 的每个读区间必须被**严格更早节点**的写区间并集覆盖（经 subbuf 别名解析到 root 偏移）；
  通过 → 进 arena（解锁软 pin：`existing_subbuf_parent` 嵌套 subbuf、`multi_producer`、`zero_written`、
  `read_before_write`，并加 order/reuse 强边）；未证明的 TEMP → 顶层 pin `needs_fresh:<reason>`
  （`region_uncovered`/`no_writer`/`conv_blob`/`tma_geometry`/`gather_args`/`quant_args`/`asm_args`/`unknown_ref`/
  `bad_range`/`unknown_kernel`/`self_rw` 等，fail-closed，保留初始零，避免 arena 残留）；硬 pin（模型输入/IO/图输出/
  显式 pin）不变。图有反向边等全局不安全情况整体禁用证明并 fail-closed。
- **未证明 TEMP 核查（合理，无无谓钉住）**：mnist 14 个 `needs_fresh:region_uncovered` = 12 个 pooling gather 中间缓冲
  （`v_Pooling66_Output_0__pool5_v0..v3` 10368B、`v_Pooling160_Output_0__pool11_v0..v8` 4608B）+ `v_Times212_Output_0`
  （4128B，conv 写 32B payload 后 `tile_add_f16` 读 1024B 含未写 slack）；mobilenetv2 50 个 =
  `v_472__pool3886_v0..v48`（9216B，gather 写 5120B payload）+ `v_472__pool3886_scaled`；densenet121 0 个；
  均为 gather payload/slack 或 conv `+4096` slack 被后续 TMA 读越出已写范围，必须钉。candy/mosaic 975、
  squeezenet11 179、efficientnet 74、googlenet/inceptionv1 各 51 等同理。
- **基线**（`/tmp/kc_p3_run/survey_t104_final.py` → `survey_t104_final.json`，2026-12-22 21:38，host-only）：
  15 模型 before 6,093,246,944B → after 1,482,343,720B（**-75.7%，4.111×**）。

| 模型 | before MB | after MB | saved | bufs 前→后 | plan MB（后） | edges 前→后 | proven / unproven | needs_fresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| candy | 1142.0 | 115.4 | 89.9% | 7255→1768 | 12.86 | 26861→76945 | 4974 / 1628 | 975 |
| mosaic | 1142.0 | 115.4 | 89.9% | 7255→1768 | 12.86 | 26861→76945 | 4974 / 1628 | 975 |
| googlenet | 761.1 | 98.1 | 87.1% | 2202→479 | 3.67 | 6358→19550 | 1643 / 276 | 51 |
| inceptionv1 | 730.8 | 108.7 | 85.1% | 2201→572 | 3.45 | 6067→18681 | 1522 / 356 | 51 |
| densenet121 | 677.5 | 269.1 | 60.3% | 2435→789 | 4.92 | 8450→23000 | 1436 / 327 | 0 |
| efficientnet_lite4 | 520.4 | 233.8 | 55.1% | 11147→3106 | 34.54 | 43580→115742 | 7957 / 1507 | 74 |
| tinyyolov2 | 257.8 | 126.8 | 50.8% | 10753→3432 | 8.53 | 16714→42592 | 7115 / 65 | 4 |
| mobilenetv2 | 257.0 | 142.3 | 44.6% | 2726→516 | 7.73 | 13179→33455 | 2176 / 144 | 50 |
| resnet18_v2 | 158.8 | 69.2 | 56.4% | 864→181 | 2.46 | 3772→9087 | 640 / 73 | 0 |
| super_resolution | 145.2 | 70.9 | 51.2% | 406→143 | 3.53 | 7286→14954 | 139 / 130 | 0 |
| squeezenet11 | 96.7 | 36.5 | 62.3% | 938→347 | 1.58 | 2570→7350 | 571 / 265 | 179 |
| ultraface_rfb320 | 88.6 | 36.1 | 59.3% | 628→226 | 1.12 | 2301→6227 | 368 / 124 | 2 |
| shufflenetv2 | 72.9 | 33.6 | 53.9% | 645→229 | 3.31 | 10461→22703 | 408 / 96 | 0 |
| emotion_ferplus | 41.8 | 25.9 | 38.1% | 376→102 | 0.68 | 1060→2395 | 260 / 29 | 1 |
| mnist | 0.7 | 0.4 | 33.1% | 63→33 | 0.030 | 59→104 | 30 / 20 | 14 |

  plan 文本因 order/reuse 边增加约 +3–10%（edge 2.4–3×，内存优先）；buf 行数显著下降。
- **测试/回归**（2026-12-22 21:31–21:38 本轮改后）：`test_xmnpu_memplan.py` **37/37**（57.20s；含精确几何 fail-closed
  用例、mobilenetv2 `s_cwidth` 部分写/读 slack 回归用例、regions 别名与 compile opt-in）；`test_xmnpu_p3_compare.py`
  17/17；p3_compat 5/5；compile 28/28；passes 24/24；ir 34/34；lowering 99/99；conv_guard 11/11；guard **171/171**；
  preflight **56/56**；QA **26/26**；`test_xmnpu_fsr402_full.py` 本地全过；`test_xmnpu_fsr402_chunks.py` 5/5；
  `test_xmnpu_p3_autosplit.py` 16/16。15 模型 base vs 新默认 memplan local-only e2e：**15/15 ok、bitwise_equal=True、
  compare_pass=[True,True]、device_ran=False**（`/tmp/kc_p3_run/t104_e2e_all.json`，合计 212.8s）。
- **开关/默认策略**：`--memplan`（默认 False）开启后写覆盖证明始终开启；`--memplan-regions` 为兼容别名（与默认
  memplan 同 plan），不再有“实验 regions 更快但未证明”的独立路径；`tools/xmnpu_compile.py` docstring 与 CLI help
  已同步（与 kc-ir 协调后最小 hunk，仅文档）。回滚：去掉 `--memplan` 即回默认冻结 plan。
- **限制**：未知 kernel 或不可解码几何会保守回退（相应 TEMP 被 pin，收益降低）；gather/conv slack 读的 TEMP 仍被 pin
  （后续可把 slack 纳入证明或改低层语义进一步优化，未做）；plan 文本略增；真机抽验已通过（见 §3.8.1）。

### 3.8.1 真机抽验（2026-12-22 22:08–22:13，lead 批准窗口，6/6 device PASS）

- **范围/流程**：lead 批准窗口内仅做 `mnist` / `mobilenetv2` / `densenet121` 的 base（无 `--memplan`）vs 新默认
  `--memplan` 各一次，共 6 次 device 运行；驱动 `/tmp/kc_p3_run/dev_window_memplan_t104.py`（`--check` 本地 dry-run
  先 PASS：3 模型 base/memplan local 逐位一致、plan sha 不同、top buf 下降；device 运行持 `.devlock` flock +
  `timeout 600`，每次前后 health：uid=0、boot_id 必须为 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime 单调、
  无其他 runner；失败即停不重试；`densenet121` 为 extended suite，按 lead 批准显式传 `allow_extended_device=True`）。
- **记录**：22:03 首次 preflight 因驱动 `health()` 键名不一致（读 `root_uid0`，实际键为 `root_ok`/`root_id`）中止，
  `models=[]`、0 次 device 运行，保留为 `models/reports/p3_memplan_spotcheck_aborted.json`；修正后重跑：
  `models/reports/p3_memplan_spotcheck.json`（22:08–22:09，mnist/mobilenetv2 4 次 device 运行 PASS，densenet121
  因缺 `allow_extended_device` 在 device 阶段被 suite gate 拦截、未触设备）；加 `--resume` 合并后最终报告
  **`models/reports/p3_memplan_spotcheck_2.json`**（status=pass，6 次 device 运行全部 PASS），证据
  `models/reports/evidence/p3_memplan_20261222_221209/`（6 份 device.log/report.json + driver.py + report + sha256sums）。
- **结果**（base → memplan；输出均 `bitwise_equal=True`、0 sha mismatch、device rc=0、device compare pass、
  local interpret vs golden pass；base/memplan 计划 sha 均可区分）：

| 模型 | tile_backend | base plan sha256 | memplan plan sha256 | plan bytes | top buf bytes | compile s（base/mp） | device run s（base/mp） | push s（base/mp） | 输出 sha256 |
|---|---|---|---|---:|---:|---|---|---|---|
| mnist | off | `5c650c47…2393f4` | `57a9f87f…222e2c` | 26,354 → 29,615 | 650,336 → 435,296（-215,040） | 0.0054 / 0.0113 | 0.148 / 0.139 | 0.48 / 0.52 | `0c602f48…0fa13f` |
| mobilenetv2 | off | `04a6102f…185ce6` | `8fd64076…b676b0` | 6,862,858 → 7,727,965 | 257,008,572 → 142,326,328（-114,682,244） | 1.2054 / 2.8060 | 6.232 / 5.265 | 11.76 / 11.87 | `e16bfe49…2dda` |
| densenet121 | tileir | `74a6edaf…c7833` | `e3ad7dde…ce558` | 4,357,751 → 4,917,540 | 677,481,492 → 269,134,928（-408,346,564） | 2.137 / 3.6872 | 5.013 / 4.712 | 19.44 / 17.73 | `0edc800c…4805d` |

- **健康**：pre/post `ok=True`、boot_id 全程 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、root_ok True、uptime
  411,461.86 → 411,772.42s 单调、MemAvailable 9,372,716 → 8,913,300 kB、/data free 182,828,676 kB、
  other_runner_pids=[]；未触系统分区，只写 `/data/local/tmp/fsr4_npu/xmnpu/m1_e2e` 与 `/tmp`。
- **结论**：新默认 `--memplan`（精确读写几何 + fail-closed 写覆盖证明）在 mnist / mobilenetv2 / densenet121 真机输出
  与 base 逐位一致，mobilenetv2 旧 regions 失配问题不再复现；默认仍不开启 `--memplan`、冻结 plan sha 未变。
  复现：`tools/mlvenv/bin/python /tmp/kc_p3_run/dev_window_memplan_t104.py --check`（本地 dry-run）；
  真机窗口需 lead 批准，驱动 `--resume models/reports/p3_memplan_spotcheck.json` 只补跑未完成模型。

## 4. 局限与后续

- **运行时语义依赖强边**：arena 槽位复用通过 `edge prev_user new_producer` 保序；默认 `--strong-edges` 开启，
  若后续 runner 支持更细粒度的 per-buffer 依赖可减少 edge 数。`--no-strong-edges` 仅作对比实验，不用于真机/发布。
- **多生产者/先读后写**：保守 pin，不参与复用；未做 buffer 重命名或图改写来消除这些模式。
- **只读共享按整字节精确匹配**，不做内容前缀/子区间共享或布局重排；零缓冲仅合并 plan 中 `zero` init 且从未
  被写的 buffer。
- **不修改 `comp["bufs"]`**：runtime 传到 staging 的 init/hex 仍按原 buffer 名；新增的 `subbuf`/arena 只在 plan
  中表达。若未来需要减小 `comp["bufs"]` 体积，需与 kc-ir 协调 out-of-range 扩展。
- **嵌套 subbuf 不支持**：已有 `subbuf`（当前 M1 plan 没有）原样保留并 pin。
- 与 kc-ir task-83 / kc-asm task-79（int8/f32 precision 通路）的兼容性组合测试：`tools/test_xmnpu_p3_compat.py` 现
  **5/5 PASS 无 skip**（`tools/xmnpu_onnx_int8.py` 已落盘）：f16 默认/opt/memplan/opt+memplan/affine 编译 ok 且 fnv64 逐位一致；
  f32 非量化仍 `lowering_unsupported`（CLI exit 3）；f32 int8 图抛 `E_INT8_COMPILE_NOTIMPL`（compile 侧 int8 发射尚未集成，
  CLI exit 2 无 Traceback，待 kc-ir/kc-asm 完成 `lowering` 识别后自动切换为编译+逐位对比）；int8 图经 passes
  （fold/simplify/identity/conv_affine/fuse/dce）后 `lower_int8_graph+interpret_ir` 与 golden 逐位一致。
  注意 `compile_model` 直接调用 f32 int8 图时需显式 `precision="f32"`。
- 真机运行（P3 对照队列、FSR4 1080p `--device-verify-1080p`）受设备窗口串行控制；**FSR4 1080p 已于 2026-12-22 14:22
  真机 PASS（packed plan 62 段、14/14 逐位 0 mismatch、+4096 零尾校验通过、设备健康，见 §3.6）**，满足 Gate M3 的 1080p 无
  `--split-nodes` 手工规避要求（auto-split 62 段）。P3 对照队列真机比对待后续窗口；若再跑失败仍按捕获输出离线分析。
- `xmnpu_fsr402_full.py --device-verify-1080p` 默认 `host_compare=False`（主机 38GB interpret 不可行），只对 fsr4_ref golden
  `res[0..13]` 逐元素比对；如需中间层定位，单独用 `--stage-only`/compile-only 产物离线复现。
- **写覆盖证明保守面（task-104 已修复，§3.8）**：写覆盖证明在 `--memplan` 下始终开启，按每 kernel 精确读写几何
  验证每个读区间是否被严格更早写覆盖；通过才进 arena 并解锁软 pin（existing_subbuf_parent/multi_producer/
  zero_written/read_before_write）；未证明 TEMP 顶层 pin `needs_fresh:<reason>`（fail-closed，保留初始零）；未知 kernel/
  不可解码几何保守回退。15 模型默认 memplan **6093.2→1482.3 MB（4.11×，-75.7%）**；`--memplan-regions` 为兼容别名
  （同 plan）。旧实验 regions 于 2026-12-22 16:26 真机抽验 FAIL（mobilenetv2 431/1000、max_abs=0.3743；mnist PASS；
  densenet121 未跑，fail-stop）已由精确几何修复取代；**新默认/新证明的真机抽验（mnist/mobilenetv2/densenet121 base vs
  memplan）已通过 6/6 device 运行（§3.8.1）**。plan 文本因 edge 增约 +3–10%（edge 2.4–3×）。
- **未证明 TEMP 与 slack 读**：gather payload（+4096 slack）与 conv 部分写/读 slack 的 TEMP 被 `needs_fresh:region_uncovered`
  钉顶层（mnist 14、mobilenetv2 50、candy/mosaic 975、squeezenet11 179、efficientnet 74 等，均核查为真实越界读，§3.8）；
  后续可把 slack 读纳入几何或改低层语义以减少 pin（未做）。
- **IO/常驻优化真机 A/B（已完成）**：`--pool-in-files`/`--io-cache`/`--pull-tar`/`--batch` 全部 opt-in，默认路径不变；
  960x544/1920x1080 A/B 全 PASS、14/14 逐位一致（§3.7.5，报告 `models/reports/p3_fsr4_io_bench.json`，不覆盖
  `p3_fsr4_1080p_device_3.*`）；opt_warm wall -21.4%/-24.7%、stage -54.3%/-55.3%、runner -19.8%/-28.3%；
  首轮 cache 失败（shell 引号）已修复并单测覆盖；IO cache 仅在 `/data/local/tmp/fsr4_npu/io_cache` 写文件，失败回退 legacy；
  opt_warm 1080p stage 19.2s 仍可优化（plan/ELF 缓存）。
- **task-104 真机抽验（已完成，2026-12-22 22:08–22:13，lead 批准窗口）**：模型 mnist（off）、mobilenetv2（off）、
  densenet121（auto→tileir）；base vs 新默认 `--memplan` 各一次 device，共 6 次运行全部 PASS、输出逐位一致、
  rc=0、健康检查（preflight/postcheck、boot_id 不变、uptime 单调、无残留 runner）。报告
  `models/reports/p3_memplan_spotcheck_2.json`（schema `xmnpu.p3.memplan_spotcheck.v1`，自动唯一名，不覆盖旧报告；
  22:03 首次 preflight 键名 bug 中止记录保留为 `p3_memplan_spotcheck_aborted.json`，22:08 首轮 4 次 PASS 记录保留为
  `p3_memplan_spotcheck.json`），证据 `models/reports/evidence/p3_memplan_20261222_221209/`。driver：
  `/tmp/kc_p3_run/dev_window_memplan_t104.py`（`--check` 本地 dry-run，`--resume <report>` 只补跑未完成模型；
  `E2E.run_case(mode="device", timeout=600, allow_extended_device=(densenet121))`，持 `.devlock` + timeout）。
  命令：`tools/mlvenv/bin/python /tmp/kc_p3_run/dev_window_memplan_t104.py --check`（本地）；真机需 lead 批准。
- **`--batch` runner 状态**：已本地交叉编译（aarch64 179,896B）；2026-12-22 16:21 真机 64x40 冒烟 PASS（3 jobs 单 Rt、
  `BATCH_JOB_OK 0/1/2`、`BATCH_DONE jobs=3`、job2 warm 1.0s vs cold 3.5s、输出与逐次运行逐位一致）；默认非 batch 路径未改；
  若异常按 AGENTS.md 立即停止、离线复现，不试错。

## 5. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"

# 测试（37/37：含 4 模型 local-only e2e 逐位、regions/pack_in/IO/精确几何 fail-closed 相关用例）
tools/mlvenv/bin/python tools/test_xmnpu_memplan.py

# 单模型分析与 plan 输出
tools/mlvenv/bin/python tools/xmnpu_memplan.py models/prepared/mnist.onnx \
  --precision f16 --default-batch 1 --json --out-plan /tmp/mnist_mem.xkg

# regions 兼容别名分析（15 模型 survey / 单模型；与默认 memplan 同 plan）
tools/mlvenv/bin/python tools/xmnpu_memplan.py models/prepared/mnist.onnx \
  --precision f16 --default-batch 1 --memplan-regions --json --out-plan /tmp/mnist_regions.xkg
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mnist.onnx \
  --precision f16 --default-batch 1 --memplan-regions --json --out /tmp/xmnpu_regions_out

# 15 个 M1 模型离线基线（JSON）
tools/mlvenv/bin/python tools/xmnpu_memplan.py --all-m1 --json --out-json /tmp/memplan_all_m1.json

# task-104 15 模型最终 survey（host-only；before→默认 memplan 1482.3MB / 4.11×）
tools/mlvenv/bin/python /tmp/kc_p3_run/survey_t104_final.py
# 15 模型 base vs 新默认 memplan local-only e2e 逐位（device 未触）
tools/mlvenv/bin/python /tmp/kc_p3_run/t104_e2e_all.py

# compile opt-in 端到端
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mnist.onnx \
  --precision f16 --default-batch 1 --memplan --json --out /tmp/xmnpu_mem_out

# 6 模型 × 5 模式对照 + 冻结 manifest（host-only）
tools/mlvenv/bin/python tools/xmnpu_p3_compare.py \
  --models mnist,super_resolution,emotion_ferplus,densenet121,mobilenetv2,googlenet \
  --modes base,opt,memplan,affine,autosplit --local-golden \
  --json-out models/reports/p3_compare_queue.json \
  --md-out models/reports/p3_compare_queue.md \
  --manifest-out models/reports/p3_plan_manifest.json --work-root /tmp/kc_p3_run/queue_work
tools/mlvenv/bin/python tools/test_xmnpu_p3_compare.py     # 17/17
tools/mlvenv/bin/python tools/test_xmnpu_p3_compat.py      # 5/5

# FSR4 1080p 路线报告 / staging 演练 / 真机（最后一条仅 lead 放行后）
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --shape 1920x1080 --compile-only \
  --route-report models/reports/p3_fsr4_1080p_route.json
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p --stage-only
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p --stage-only \
  --pool-in-files --io-cache --pull-tar
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p \
  --pool-in-files --io-cache --pull-tar            # 仅 lead 放行窗口
tools/mlvenv/bin/python /tmp/kc_p3_run/dev_window_io_ab.py --variants legacy,opt_cold,opt_warm \
  --report models/reports/p3_fsr4_io_bench.json    # IO A/B driver（仅 lead 放行窗口）
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py    # 本地默认全通过（64x40/320x240/compile_only）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_chunks.py  # 5/5（--full 6/6）

# 回归底线（2026-12-22 task-104 实测：QA 26/26、guard 171/171、preflight 56/56、compile 28/28、
# passes 24/24、memplan 37/37、compare 17/17、compat 5/5、ir 34/34、lowering 99/99、
# conv_guard 11/11、autosplit 16/16、fsr402_chunks 5/5、fsr402_full 本地全过）
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_passes.py
tools/mlvenv/bin/python tools/test_xmnpu_memplan.py
tools/mlvenv/bin/python tools/test_xmnpu_p3_compare.py
tools/mlvenv/bin/python tools/test_xmnpu_p3_compat.py
```

*最终更新：2026-12-22 21:45（kc-p3，task-104）*
