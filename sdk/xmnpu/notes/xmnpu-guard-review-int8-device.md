# xmnpu guard 审查 — P1 int8 整图 device gate / budget（离线）

- 审查时间：2026-12-23 16:00–16:45（Asia/Shanghai）
- 审查范围：`models/prepared/{mobilenetv2_int8,shufflenetv2_int8}.onnx` 的整图 plan、所引用 ELF、guard strict/no-waiver、结构/预算、R2 1080p 对照与真机窗口建议。
- 约束：纯离线；未触设备、未改 `tools/xmnpu_guard.py`、未登记、未 commit。临时产物在 `/tmp/kcrev_int8/`；17:00 复审新增 `tools/xmnpu_int8_full_device.py`、`tools/test_xmnpu_int8_full_device.py` 与 `artifacts/xmnpu/int8_full/elfs/` 两个 elem ELF 副本；18:05 复审新增 `artifacts/xmnpu/int8_full/plans/{shuffle,mobile}/plan.xkg`。
- 结论（18:05 更新）：**B6 已修复，离线 gate 可放行 shuffle 单帧窗口（待 lead 批准）**。首版（§0–§10）的 exactconv 引用错误、动态 elem ELF 未落盘已在 17:00 重编中修复（§11.1）；B6 的 `quant.elf` 双版本冲突已通过 plan token 拆分（`quant.elf` + `quant_stock.elf`）和 gate 脚本 flat `--elf-dir` 同时 stage 两个 token 解决（§12）。guard strict 对 B6 plan PASS（仅 `PLAN_LARGE_INSTANTIATE` 警告）；仍必须用 R2 分段路径，不能单次 instantiate。
- 17:00 复审更新见 §11；18:05 B6 修复复审见 §12；§0–§10 保留 16:00 首版记录。

## 0. 结论摘要（16:00 首版记录；当前结论见 §12）

| 项目 | 结论 |
|---|---|
| 当前 guard strict | shuffle FAIL errors=4260；mobile FAIL errors=9509（均为 `PLAN_ELF_UNRESOLVED` + `PLAN_KERNEL_MISSING`） |
| 当前 guard no-waiver | shuffle FAIL errors=4843；mobile FAIL errors=9918（另含 stock ELF policy findings） |
| 根因 | `exactconv.elf` 缺 int8 内核（665/1342 节点）；`elem_87a4f668.elf`/`elem_5085be8a.elf` 未生成（3595/8167 节点） |
| 修复后 guard strict | 临时修复 plan + 生成 elem ELF 后：shuffle PASS errors=0 warnings=1 waived=4604；mobile PASS errors=0 warnings=1 waived=5651 |
| 修复后 no-waiver | 仍 FAIL（policy findings 未豁免）；设备门禁使用默认 waiver 的 strict 即可 |
| 是否需要 guard 登记 | **不需要新增 SHA 登记**：`exactconv_int8.elf` 与动态 elem ELF 均走 builder provenance；plan 不登记。设备门禁必须自己 pin plan/ELF SHA |
| 单次 instantiate | 不可行：81,907 / 191,531 节点远超观测上限 7,081 节点；必须 R2 `--split-nodes 3000` 分段 |
| 预算 | mobile 3.039 GB buffers / ~64 段 / 估计 ~100 s；shuffle 0.987 GB / ~28 段 / 估计 ~45 s；R2 1080p 参考 2.174 GB / 62 段 / 96.716 s |
| 真机窗口 | 修复 + 重新编译 + guard strict PASS + bundle 含 elem ELF 后，先 shuffle 单帧 R2，再 mobile；失败即冻结 |
| 关键澄清 | lead 提到的 44 s / 3.3 s 是 **R1c `--reuse-subgraph`**（1/14 输出错误），不是 R2；R2 1080p 实测 96.716 s / instantiate 23.895 s |

## 1. 产物与 SHA

### 1.1 整图 plan

| 模型 | 文件 | 字节 | SHA256 |
|---|---|---:|---|
| shuffle | `/tmp/kcrev_int8/shuffle/plan.xkg` | 42,089,151 | `40ed7d3d1346ea96a0f2c5817a335c2e0b774c512fda1c2e78a2a093d590dfdb` |
| mobile | `/tmp/kcrev_int8/mobile/plan.xkg` | 102,254,277 | `54303e13822c87dd0b6e1fa557f1c5099a326f37a3cc90585076530b67c8cdca` |
| shuffle（临时修复 exactconv token） | `/tmp/kcrev_int8/shuffle/plan_fixed.xkg` | 42,092,476 | `bb7f8aa012d4efd2c2d376393d673603dc8b2d490c5ec486409bfbe72077211d` |
| mobile（临时修复 exactconv token） | `/tmp/kcrev_int8/mobile/plan_fixed.xkg` | 102,260,987 | `466f3ebd0379dacf02ccb4c949558807af0f28e88d0dcfb346c7db709f763c39` |
| R2 1080p 参考 | `artifacts/xmnpu/p3fusion/evidence/r2_1080p_20261223_1320/` | 118,404,990 | `c1d510984daac1e20a62c23a33e9578089d7a7d8bb0d30e075cd97d0e36363bc` |

- 原始 plan 由 `tools/xmnpu_compile.py` 离线编译生成；编译报告 `compile_report.json` 的 `status=ok`，`lowering_stats`：mobile `native_qdq_converted=3, int8_native_expanded=69`；shuffle `52/189`。
- 修复 plan 仅把 node 行的 `exactconv.elf` 替换为 `exactconv_int8.elf`（每节点 +5 字符；mobile +6,710 B，shuffle +3,325 B），其余内容不变。

### 1.2 动态 elem ELF（由 `GC.write_elem_elf(compiled, out_dir)` 生成）

| 文件 | 字节 | SHA256 | 内核数 |
|---|---:|---|---:|
| `/tmp/kcrev_int8/shuffle/elfs/elem_87a4f668.elf` | 92,912 | `021b58e9cd5000d68bbf937e8ac2dd818be47674330267d6c14965a99b7f3d84` | 56 |
| `/tmp/kcrev_int8/mobile/elfs/elem_5085be8a.elf` | 275,280 | `22f970a5df4151d79267ac163e0cd951e1cd7a331a73442829c675a00f075e1e` | 167 |

- 生成方式：`XC.compile_model(...)` 返回 `res.compiled`，再 `GC.write_elem_elf(res.compiled, out_dir)`；`tools/xmnpu_compile.py` 本身只写 `plan.xkg`，不写 elem ELF（`tools/xmnpu_compile.py:785`）。
- `tools/xmnpu_kgraph_bundle.py:227-236` 的 bundle 导出会调用 `GC.write_elem_elf`；整图真机 bundle 必须包含这两个文件。

### 1.3 关键 ELF

| 文件 | 字节 | SHA256 | guard 归属 |
|---|---:|---|---|
| `artifacts/xmnpu/kernels/exactconv_int8.elf` | 325,192 | `bf2b16917ba24db4814c28afa5ed1d5555d93a7d0195e4429817f1f050b1bac1` | builder provenance（不在 REVIEWED/BASELINE） |
| `artifacts/xmnpu/kernels/exactconv.elf` | — | `80412fba366ee4ebd40b5647f1fcd714e086adc7710edcb2280e9bfe0f6bf7b2` | BASELINE；缺 int8 内核 |
| `artifacts/xmnpu/kernels/quant.elf` | — | `cfe94bbb4c9d22dc1c2c4658f16116a6ad3f44e4b9c4243f6942b16d494c5ef6` | BASELINE |
| `artifacts/xmnpu/quantraw/quant.elf` | — | `7277158824abe5f1d9ebdf4fa25d6402e0fffc54156ef2425edd95c59707f9ac` | BASELINE；guard 解析 int8 quant 内核到该文件 |

- `exactconv_int8.elf` 含 37 个 `ExactConv_u8_ws8_p1_c*_o*_f32Kernel`；shuffle 需要的 19 个、mobile 需要的 25 个全部存在（脚本核对 missing=0）。
- 动态 elem ELF 的 56/167 个 `ElemAffineF32Kernel_*` 全部存在（missing=0）。
- 未引用 loop8、S1b、S1c_b、S1c_c 或任何 DEVICE_FAILED ELF/plan。

## 2. Guard 结果

### 2.1 原始 plan（未修复）

| 模型 | 模式 | 结果 | errors | warnings | waived | 主要 code |
|---|---|---|---:|---:|---:|---|
| shuffle | strict（默认 waiver） | FAIL | 4260 | 1 | 599 | `PLAN_ELF_UNRESOLVED` 3595；`PLAN_KERNEL_MISSING` 665 |
| shuffle | `--no-waiver` | FAIL | 4843 | 1 | 0 | 上述 + `ISA_SYNC_UNVERIFIED` 437 + `ISA_CTRL_UNCONFIRMED` 80 + `ISA_CTRL_UNVERIFIED` 66 |
| mobile | strict（默认 waiver） | FAIL | 9509 | 1 | 425 | `PLAN_ELF_UNRESOLVED` 8167；`PLAN_KERNEL_MISSING` 1342 |
| mobile | `--no-waiver` | FAIL | 9918 | 1 | 0 | 上述 + `ISA_SYNC_UNVERIFIED` 307 + `ISA_CTRL_UNVERIFIED` 54 + `ISA_CTRL_UNCONFIRMED` 48 |

- 两个 plan 的 `warnings=1` 均为 `PLAN_LARGE_INSTANTIATE`（非可豁免 WARN；`--fail-on-warn` 会失败）。
- `PLAN_ELF_UNRESOLVED` 的 elem 缺失是硬错误；`PLAN_KERNEL_MISSING` 的 exactconv 内核缺失是硬错误。二者都不是 plan-SHA waiver 能覆盖的。

### 2.2 临时修复后（exactconv token + 生成 elem ELF，`--elf-root /tmp/kcrev_int8/elfroot2`）

| 模型 | 模式 | 结果 | errors | warnings | waived |
|---|---|---|---:|---:|---:|
| shuffle | strict | **PASS** | 0 | 1 | 4604 |
| shuffle | `--no-waiver` | FAIL | 4588 | 1 | 0 |
| mobile | strict | **PASS** | 0 | 1 | 5651 |
| mobile | `--no-waiver` | FAIL | 5635 | 1 | 0 |

- 修复后 strict 的 `waived` 是 stock/baseline ELF 与 builder-provenance ELF 的 policy findings；`warnings=1` 仍是 `PLAN_LARGE_INSTANTIATE`。
- 设备门禁使用默认 waiver 的 strict；`--no-waiver` 仍 FAIL 是预期（policy findings 未豁免），不阻断设备门禁。

### 2.3 ELF builder provenance

| ELF | 结果 | errors | warnings | waived | infos |
|---|---|---:|---:|---:|---:|
| `exactconv_int8.elf` | ok | 0 | 3389 | 3389 | 1 |
| `elem_87a4f668.elf` | ok | 0 | 616 | 616 | 1 |
| `elem_5085be8a.elf` | ok | 0 | 1837 | 1837 | 1 |

- 三者均通过 guard 的 builder provenance；不需要把 SHA 加入 `REVIEWED_P1_ELF_SHA256`/`BASELINE_ELF_SHA256`。
- `exactconv_int8.elf` 当前不在 REVIEWED/BASELINE；若未来 provenance 逻辑变化，需重新评估。

### 2.4 plan-SHA waiver gap（实测）

`validate_plan` 只把 plan SHA 当作 policy findings 的 waiver key，不校验 plan 内容。实测：

```bash
cp /tmp/kcrev_int8/shuffle/plan_fixed.xkg /tmp/kcrev_int8/shuffle/plan_mut_buf.xkg
sed -i 's/^buf in_input 606208 in$/buf in_input 606212 in/' /tmp/kcrev_int8/shuffle/plan_mut_buf.xkg
tools/mlvenv/bin/python tools/xmnpu_guard.py plan /tmp/kcrev_int8/shuffle/plan_mut_buf.xkg \
  --summary --elf-root /tmp/kcrev_int8/elfroot2
# => PASS (strict=True errors=0 warnings=1 infos=0 waived=4604)
```

- 把输入 buffer 从 606,208 改成 606,212 后 guard 仍 PASS。说明 guard 不 pin plan 内容；设备门禁必须自己 pin plan SHA、buffer 尺寸和 ELF SHA。
- 把 plan SHA 加入 `BASELINE_PLAN_SHA256` 只会增加 waiver，不会增加内容校验；不建议用它替代设备门禁的 SHA pin。

## 3. Plan 结构解析

### 3.1 规模

| 模型 | 行数 | node 行 | edge 行 | buf 行 | subbuf 行 | 唯一 node id | 重复 id | 最大 n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shuffle | 365,858 | 81,907 | 151,092 | 43,454 | 89,404 | 81,907 | 0 | 81,699 |
| mobile | 862,586 | 191,531 | 355,180 | 94,773 | 221,101 | 191,531 | 0 | 190,563 |

- 节点数口径：mobile plan 191,531 行 = 190,564 个唯一数字前缀 + 967 个 `_copy2d_` 拆分节点；shuffle plan 81,907 行 = 81,700 个唯一数字前缀 + 207 个 `_copy2d_` 拆分节点。`notes/xmnpu-int8-lowering.md` §16 的 mobile 190,564 是拆分前 GC 节点数，§17 的 shuffle 81,907 是拆分后 plan 节点数；plan 本身无重复 id，口径差异不是 bug，但文档应统一说明。
- 边：shuffle 151,092 条、mobile 355,180 条，均无重复边（`duplicate_extra=0`）。
- DAG：shuffle 81,907/81,907 可达，roots 898、sinks 1、isolated 0、最长路径 15,256 节点；mobile 191,531/191,531 可达，roots 1,952、sinks 2、isolated 0、最长路径 11,019 节点。
- 无 `subgraph`/`launch` 行；分段由 runner 负责。

### 3.2 buffer / subbuf

| 模型 | buf 总字节 | 最大 buf | buf flags | subbuf 总字节 | 最大 subbuf | subbuf bad ranges |
|---|---:|---|---|---:|---|---:|
| shuffle | 986,713,185 | 806,912 (`g_qzero`) | in 3213 / out 36338 / zero 3903 | 4,106,072,068 | 366,208 | 0 |
| mobile | 3,038,909,817 | 3,215,360 (`g_q_v_483_quantized_s0_r32`) | in 6696 / out 79719 / zero 8358 | 19,523,114,988 | 1,251,704 | 0 |

- 按节点首次/末次引用估算的 live peak：shuffle 8,437,760 B（node 1040），mobile 33,726,464 B（node 5549）；另有 37/36 个从未被 node 引用的 buffer（4,796,416 / 12,541,952 B）。**当前 runner 按 plan 全量分配 buffer**（R2 1080p `alloc_req_bytes=2,174,866,816` 与 plan buffer 总量同量级），所以设备预算应使用 buf 总字节，而不是 live peak。
- subbuf 是视图/别名，不是额外分配；bad ranges=0。

### 3.3 shared / dispatch / traversal / block

- TMA 节点：shuffle 81,888 个、mobile 191,530 个，全部 `shared=0x20000`；`dispatch` 取值 1..60,000（无 0），`traversal` 为 0 或 2，`block` 以 512 为主（shuffle 81,422；mobile 190,552），stock quant 节点为 `32,1,1`（shuffle 439；mobile 978）。
- 非 TMA 节点：shuffle 19 个、mobile 1 个 `quant_u8` 节点没有 `shared`/`block`/`dispatch`/`traversal`（`arg=ptr` + `arg=u64`）；这是 stock quant 节点的正常形态，guard 未报错。
- `traversal=2` 仅出现在 stock quant 节点（shuffle 439；mobile 978）；其余为 0。
- `shared=0x20000` 是每节点 shared 属性，不是全局同时分配量；预算表只计 buffer 分配。

### 3.4 arg 形态

| 模型 | tma | u32 | u64 | ptr | va |
|---|---:|---:|---:|---:|---:|
| shuffle | 245,171 | 246,677 | 19 | 38 | 932 |
| mobile | 573,612 | 576,546 | 1 | 2 | 1,956 |

- `arg=u64` 仅出现在 `quant_u8` 节点（shuffle 19、mobile 1）；其余为 TMA/u32/ptr/va。
- 未发现负 offset/越界 subbuf；guard strict 未报 `PLAN_*` 结构错误（除缺失 ELF/kernel）。

### 3.5 每节点 ELF / kernel 审计

- shuffle：12 个 ELF token、82 个 kernel；mobile：9 个 ELF token、196 个 kernel。
- 缺失项：
  - `elem_87a4f668.elf`：3,595 节点（56 kernel）未落盘；
  - `elem_5085be8a.elf`：8,167 节点（167 kernel）未落盘；
  - `exactconv.elf`：shuffle 665 节点（19 kernel）、mobile 1,342 节点（25 kernel）在 stock `exactconv.elf` 中不存在，实际在 `exactconv_int8.elf`。
- 修复后：`exactconv_int8.elf` 覆盖全部 19/25 kernel；生成的 elem ELF 覆盖全部 56/167 kernel；无其他缺失。
- `quant.elf` 有两个候选：`artifacts/xmnpu/kernels/quant.elf`（`cfe94bbb…`）与 `artifacts/xmnpu/quantraw/quant.elf`（`72771588…`）；guard 对 `Quant_Infloat_Scalefloat_Outuint8_t_Gen` 解析到 quantraw，两者均 BASELINE。
- 所有已解析 ELF 均在 BASELINE 或 builder provenance；无 DEVICE_FAILED、无冻结 ELF。

## 4. 预算对照

### 4.1 证据表

| 方案 | 节点 | 边 | buf | buffer 分配 | 段数 | host wall | instantiate | 输出 | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| R2 1080p `--reuse-stream` | 185,541 | 558,244 | 353,855 | 2,174,866,816 B（alloc_bytes 2,177,404,928） | 62 | 96.716 s | 23,894.574 ms | 14/14 逐位 | **PASS**（1 帧） |
| R1c 1080p `--reuse-subgraph` | 185,541 | 558,244 | 353,855 | 同 plan | 62 | 44.825 s | 175.405 ms | 1/14 | **FAIL**（输出错） |
| R1 1080p 图模式 | 185,541 | 558,244 | 353,855 | 同 plan | — | 9.764 s | SIGSEGV | 0/14 | **FAIL**（instantiate 崩溃） |
| int8 shuffle（修复后） | 81,907 | 151,092 | 43,454 | 986,713,185 B | 估计 28 | 估计 ~45 s | 估计 ~10 s | 待真机 | 未跑 |
| int8 mobile（修复后） | 191,531 | 355,180 | 94,773 | 3,038,909,817 B | 估计 64 | 估计 ~100 s | 估计 ~24 s | 待真机 | 未跑 |

- R2 1080p 证据：`artifacts/xmnpu/p3fusion/evidence/r2_1080p_20261223_1320/r2_device_result.json`；runner `xmnpu_kgraph_run_r2` SHA `9c748699dc7ddff90302913b2cf1ed6a296e44893cc4576fbfd1e99d59e6ff1f`；flags `--reuse-stream --reuse-progress --reuse 1 --timing --quiet --split-nodes 3000 --no-inspect`；timeout 900 s；mem_available 8,789,416 kB（postcheck 9,302,120 kB）。
- R1c 44.825 s / setup 3.300 s 是 `--reuse-subgraph` 路径，输出仅 1/14；**不是 R2**。lead 提到的 “R2 PASS 44 s / instantiate ~3.3 s” 与当前证据不符：R2 是 96.716 s / instantiate 23.895 s；3.3 s 是 R1c 的 setup 时间。预算结论必须用 R2 的 96.716 s，不能用 44 s。
- R2 1080p 的 2.17 GB buffer 分配与 int8 mobile 的 3.04 GB 对比：mobile 是 R2 的 1.40×；shuffle 是 R2 的 0.45×。R2 运行前 mem_available 8.79 GB，mobile 3.04 GB 理论上可容纳，但需监控内存/句柄；shuffle 风险更低。
- 段数估算：R2 185,541 节点 / 62 段 ≈ 2,993 节点/段，与 `--split-nodes 3000` 一致；mobile ceil(191,531/3000)=64 段，shuffle ceil(81,907/3000)=28 段。实际段数取决于 runner 的切分，需以 `--reuse-progress` 的 `R2P` 计数为准。
- 时间估算：R2 1080p 96.716 s，其中 graph_destroy 43.578 s、instantiate 23.895 s、stream_sync 12.843 s、build 8.284 s、input_load 4.719 s；mobile 节点数 1.03×、边数 0.64×、段数 1.03×，估计 ~90–110 s；shuffle 节点数 0.44×、段数 0.45×，估计 ~40–50 s。仅为估算，首次窗口以实际 `FRAME_TIMING` 为准。
- R2 仅验证 1 帧；多帧复用未验证。R2 每帧仍重建 graph+exec（按段），不是“零重建”。R1/R1c 为非默认路径；R1c 输出错误，不能用于交付。

## 5. Blockers 与修复建议

### B1（硬阻塞）int8 exactconv 引用了错误的 ELF

- 现象：plan node 为 `exactconv.elf ExactConv_u8_ws8_p1_c*_o*_f32Kernel`；stock `exactconv.elf` 只有 f16 内核，int8 内核在 `exactconv_int8.elf`。
- 根因：`tools/xmnpu_int8_ops_proto.py:817-819` 构造 exactconv node 时没有 `elf` 字段；`tools/xmnpu_graph_compiler.py:889` 使用 `elf=nd.get("elf", KX.ELF_NAME)`，默认 `exactconv.elf`。
- 修复：在 `build_qconv_ir` 的 exactconv node 增加 `"elf": "exactconv_int8.elf"`（或让 GC 按 spec 选择 int8 ELF）。重新编译后 plan SHA 会变化；需重新跑 guard strict 和测试。
- 验证：临时把 node 行 `exactconv.elf` 替换为 `exactconv_int8.elf` 后，guard strict 从 FAIL 变为 PASS（见 §2.2）。

### B2（硬阻塞）动态 elem ELF 未随 plan/bundle 落盘

- 现象：plan 引用 `elem_87a4f668.elf` / `elem_5085be8a.elf`，但 `artifacts` 与编译输出目录都没有；guard 报 `PLAN_ELF_UNRESOLVED`。
- 根因：`tools/xmnpu_compile.py` 只写 `plan.xkg`；动态 elem ELF 需要 `GC.write_elem_elf(compiled, out_dir)` 或 `export_runtime_bundle` 才生成。
- 修复：编译/打包流程调用 `GC.write_elem_elf`，把两个 elem ELF 放入 bundle 的 ELF 目录；设备 gate 必须校验其 SHA。
- 验证：生成后 guard strict PASS（见 §2.2）；两个 ELF 均通过 builder provenance。

### B3（门禁）plan 内容不被 guard pin

- `validate_plan` 只把 plan SHA 作为 waiver key；实测改 buffer 尺寸仍 PASS（§2.4）。
- 修复：设备 gate 必须 pin 原始/修复后 plan SHA、ELF SHA、input/expected SHA；不要依赖 guard 的 plan SHA waiver 做内容校验。

### B4（分段）单次 instantiate 不可行

- guard `PLAN_LARGE_INSTANTIATE`：阈值 4,096 节点；观测单次 instantiate 上限 7,081 节点 / 1,622,452 arg-bytes；两个 int8 plan 为 81,907 / 191,531 节点。
- 修复/运行：必须使用 R2 `--reuse-stream --split-nodes 3000 --no-inspect`（或等价分段）；不能单次 instantiate。`PLAN_LARGE_INSTANTIATE` 是非可豁免 WARN，`--fail-on-warn` 会失败；设备门禁使用 strict 默认 waiver 时可通过，但必须分段。

### B5（证据）整图 int8 尚无真机证据

- 现有真机证据是单节点/切片（如 v480、quant DD 探针）和 R2 1080p f16 图；整图 int8 未跑过。
- 修复 B1/B2 后，先跑 shuffle（较小），再 mobile；不要直接上 mobile。

## 6. 最小风险真机 smoke 建议（待 lead 批准）

前置条件（全部满足才申请窗口）：

1. B1 修复并重新编译；B2 生成 elem ELF 并放入 bundle；guard strict 对修复后 plan PASS（errors=0；warnings=1 可接受但必须分段）。
2. 设备 gate pin：plan SHA、`exactconv_int8.elf` SHA、两个 elem ELF SHA、input/expected SHA；拒绝未登记/冻结/loop8/S1b/S1c_b/S1c_c。
3. 使用 R2 runner `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r2`（SHA `9c748699…`），flags：
   `--reuse-stream --reuse-progress --reuse 1 --timing --quiet --split-nodes 3000 --no-inspect`
4. 单次、持 `.devlock`、timeout 300 s（shuffle）/600 s（mobile）、boot_id/uid/mem_available 健康检查、运行后清理远端 run_dir；失败不重试。

建议顺序：

1. **shuffle 单帧**：81,907 节点 / 28 段 / 0.987 GB buffer；预期 host wall ~45 s，输出与 golden 逐位一致；先验证 R2 分段路径在 int8 plan 上不崩、输出正确。
2. **mobile 单帧**：191,531 节点 / 64 段 / 3.039 GB buffer；预期 ~100 s；重点观察内存、句柄、instantiate 失败、输出逐位。
3. 若 shuffle 失败：保存 `R2P` 最后标记、健康前后、日志、plan/ELF SHA，冻结该 plan；不要用 mobile 试错。
4. 若 shuffle PASS、mobile 失败：冻结 mobile，保留 shuffle 证据；不要重试同一配置。
5. 若两路都 PASS：再考虑多帧复用；R2 目前只验证 1 帧。

输入/输出：`io_layout` 显示输入 `in_input`（f32，物理 NHWC，606,208 B）、输出 `v_output`（f32，1000 元素）；golden 输入/输出在 `models/golden/*_int8*.npz`。设备 gate 需把 input 文件与 output 比较范围写死（输出 4,000 B 逻辑 / buffer 4,096 B，按 golden 约定）。

## 7. 回归测试（本次实跑）

| 测试 | 结果 |
|---|---|
| `tools/test_xmnpu_guard.py` | 184/184 PASS |
| `tools/test_xmnpu_preflight.py` | 65/65 PASS |
| `tools/test_xmnpu_int8_graph_compile.py` | 11/11 PASS |
| `tools/test_xmnpu_p3_compat.py` | 6/6 PASS |
| `tools/test_xmnpu_int8_device.py` | 15/15 PASS |

- 未改 guard/GC/lowering/内核；未登记；未 commit；未触设备。
- `tools/test_xmnpu_int8_device.py` 是离线 numpy 原型测试，不是整图设备 gate。

## 8. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"

# 1) 编译整图 plan（离线）
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/shufflenetv2_int8.onnx \
  --precision f32 --default-batch 1 --json --out /tmp/kcrev_int8/shuffle
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mobilenetv2_int8.onnx \
  --precision f32 --default-batch 1 --json --out /tmp/kcrev_int8/mobile

# 2) 原始 plan guard
tools/mlvenv/bin/python tools/xmnpu_guard.py plan /tmp/kcrev_int8/shuffle/plan.xkg --summary
tools/mlvenv/bin/python tools/xmnpu_guard.py plan /tmp/kcrev_int8/shuffle/plan.xkg --summary --no-waiver
tools/mlvenv/bin/python tools/xmnpu_guard.py plan /tmp/kcrev_int8/mobile/plan.xkg --summary
tools/mlvenv/bin/python tools/xmnpu_guard.py plan /tmp/kcrev_int8/mobile/plan.xkg --summary --no-waiver

# 3) 生成动态 elem ELF（Python）
tools/mlvenv/bin/python - <<'PY'
import sys; sys.path.insert(0,'tools')
import xmnpu_compile as XC, xmnpu_graph_compiler as GC
for name, model in [('shuffle','models/prepared/shufflenetv2_int8.onnx'),
                    ('mobile','models/prepared/mobilenetv2_int8.onnx')]:
    res = XC.compile_model(model, precision='f32', default_batch=1,
                           out_dir=f'/tmp/kcrev_int8/{name}/recompile', emit_plan=False)
    GC.write_elem_elf(res.compiled, f'/tmp/kcrev_int8/{name}/elfs')
PY

# 4) 临时修复 exactconv token（仅 /tmp，不改仓库）
python3 - <<'PY'
for name in ['shuffle','mobile']:
    src=f'/tmp/kcrev_int8/{name}/plan.xkg'
    dst=f'/tmp/kcrev_int8/{name}/plan_fixed.xkg'
    with open(src) as f, open(dst,'w') as g:
        for line in f:
            if line.startswith('node '):
                line=line.replace(' exactconv.elf ', ' exactconv_int8.elf ')
            g.write(line)
PY

# 5) 构造临时 elf-root（含 artifacts 候选 + 生成的 elem ELF），再跑 guard
#    见 /tmp/kcrev_int8/elfroot2；关键命令：
tools/mlvenv/bin/python tools/xmnpu_guard.py plan /tmp/kcrev_int8/shuffle/plan_fixed.xkg \
  --summary --elf-root /tmp/kcrev_int8/elfroot2
tools/mlvenv/bin/python tools/xmnpu_guard.py plan /tmp/kcrev_int8/mobile/plan_fixed.xkg \
  --summary --elf-root /tmp/kcrev_int8/elfroot2
```

## 9. 限制与未决

- 未触设备；所有真机结论来自已有 R0/R1/R1b/R1c/R2 证据，未新增窗口。
- 未改 `tools/xmnpu_guard.py`、未登记、未 commit；修复 B1/B2 需作者改代码后重新编译/审查。
- 未验证修复后 plan 的实际设备执行；只验证了 guard strict PASS 和结构/预算。
- R2 仅 1 帧；多帧复用、长时间稳定性未验证。
- R2 1080p 的 2.17 GB buffer 与 int8 mobile 3.04 GB 的差异需在首次窗口监控；设备 mem_available 8.79 GB 是 R2 窗口值，不是 int8 窗口值。
- `notes/xmnpu-int8-lowering.md` 的 mobile 190,564 与 plan 191,531 节点口径不一致；建议文档注明“190,564 为 copy2d 拆分前 GC 节点数，plan 为 191,531”。
- lead 的 44 s / 3.3 s 数字与 R2 证据不符；本报告按 R2 96.716 s / instantiate 23.895 s 计算预算，44.825 s / setup 3.300 s 归 R1c（1/14 输出错误）。

## 10. 交付文件

- 本报告：`notes/xmnpu-guard-review-int8-device.md`
- 临时证据：`/tmp/kcrev_int8/`（plan、fixed plan、elem ELF、audit.out、audit2.out、tests.out、guard 输出）
- 新增：`tools/xmnpu_int8_full_device.py`、`tools/test_xmnpu_int8_full_device.py`、`artifacts/xmnpu/int8_full/elfs/elem_87a4f668.elf`、`artifacts/xmnpu/int8_full/elfs/elem_5085be8a.elf`
- 未修改任何现有仓库文件（除本报告）；未改 guard、未登记、未 commit。

## 11. 17:00 复审更新（重编 / quant 冲突 / gate 脚本）

### 11.1 重编结果（B1/B2 已消除）

从干净目录重编（`tools/xmnpu_compile.py --precision f32 --default-batch 1 --json --out /tmp/kcrev_int8_recheck2/{shuffle,mobile}`）：

| 模型 | plan 字节 | plan SHA256 | elem ELF | elem SHA256 |
|---|---:|---|---|---|
| shuffle | 42,092,476 | `bb7f8aa012d4efd2c2d376393d673603dc8b2d490c5ec486409bfbe72077211d` | `elem_87a4f668.elf` 92,912 B | `021b58e9cd5000d68bbf937e8ac2dd818be47674330267d6c14965a99b7f3d84` |
| mobile | 102,260,987 | `466f3ebd0379dacf02ccb4c949558807af0f28e88d0dcfb346c7db709f763c39` | `elem_5085be8a.elf` 275,280 B | `22f970a5df4151d79267ac163e0cd951e1cd7a331a73442829c675a00f075e1e` |

- 两个 plan 的 `exactconv_int8.elf` 引用分别为 shuffle 665 节点、mobile 1,342 节点；裸 `exactconv.elf` 引用为 0。`compile_report.json` 已含 `elem_elf` 字段；elem ELF 已复制到 `artifacts/xmnpu/int8_full/elfs/`。
- guard（`--elf-root /tmp/kcrev_int8_recheck2/elfroot`，含 `kernels/quant.elf` 与 `quantraw/quant.elf` 两个子目录）：

| 模型 | strict | errors | warnings | waived | `--no-waiver` errors |
|---|---|---:|---:|---:|---:|
| shuffle | **PASS** | 0 | 1 | 4604 | 4588 |
| mobile | **PASS** | 0 | 1 | 5651 | 5635 |

- 与 lead 给出的计数一致；`warnings=1` 仍为 `PLAN_LARGE_INSTANTIATE`。`--no-waiver` 仍 FAIL 是 policy findings 未豁免，不阻断默认 waiver 的设备门禁。

### 11.2 B6（硬阻塞）quant.elf 双版本冲突

- plan 同时需要 `quant_u8` 与 `Quant_Infloat_Scalefloat_Outuint8_t_Gen`：

| 候选 | 字节 | SHA256 | 含 `quant_u8` | 含 `Quant_*` |
|---|---:|---|---|---|
| `artifacts/xmnpu/kernels/quant.elf` | 5,536 | `cfe94bbb4c9d22dc1c2c4658f16116a6ad3f44e4b9c4243f6942b16d494c5ef6` | 是 | 否 |
| `artifacts/xmnpu/quantraw/quant.elf` | 35,024 | `7277158824abe5f1d9ebdf4fa25d6402e0fffc54156ef2425edd95c59707f9ac` | 否 | 是 |

- 无单一 flat `quant.elf` 覆盖两者；bundle 的 `_static_elf_candidates` 先选 `kernels/quant.elf`，导致 `Quant_*` 缺失；选 `quantraw/quant.elf` 则 `quant_u8` 缺失。guard 用 `--elf-root` 子目录可按 kernel 解析，所以 strict 能 PASS；设备 flat `--elf-dir` 不能。
- 尝试 merged quant ELF（quantraw 16 kernels + `quant_u8` 等 6 kernels，39,920 B，SHA `d73288a397ba64b60419db291aadfb65b591d9dce6039631ad946f30011d5a33`）：guard strict 对 shuffle FAIL errors=288（新 ELF 的 policy findings 未豁免），不能直接用于当前 gate；若走 merged ELF 路线，需先复审/登记或调整 waiver。
- 设备 gate 实测（`--check`）：

```text
GUARD shuffle_int8 strict=PASS errors=0 warnings=1 waived=4604 | no-waiver errors=4588
CHECK shuffle_int8 FAIL:
 - quant candidate artifacts/xmnpu/kernels/quant.elf lacks 1 required kernel(s): Quant_Infloat_Scalefloat_Outuint8_t_Gen
 - quant candidate artifacts/xmnpu/quantraw/quant.elf lacks 1 required kernel(s): quant_u8
 - QUANT_ELF_CONFLICT: no single quant.elf covers all required kernels [...]
GUARD mobile_int8 strict=PASS errors=0 warnings=1 waived=5651 | no-waiver errors=5635
CHECK mobile_int8 FAIL: (同上)
```

- 建议修复：把 plan 的 `quant.elf` token 拆成两个可区分的 basename（例如 `quant_u8.elf` 与 `quant_quant.elf`），或提供经复审/登记的 merged ELF；修复后 plan SHA 会变化，必须同步更新 gate pin 并重跑 guard strict。当前 `exactconv_int8.elf` 与动态 elem ELF 走 builder provenance，不需要新增 guard 登记。

### 11.3 设备 gate 脚本与测试

- 新增 `tools/xmnpu_int8_full_device.py`：`--check` 纯主机、不触 adb；`--run` 必须 `--confirm-window` 且单 `--variant`；pin 两 plan、所有 ELF、input/expected、R2 runner SHA；guard strict 用临时 elfroot（quant 两版本放子目录）；设备 flat dir 检测 quant 冲突并拒绝；`--run` 前本地 preflight 失败即拒绝且不触 adb；健康检查 boot_id/uid/mem_available/data_free/runner pids/.devlock；`.devlock` + `flock` + timeout 300/600；R2 flags 严格顺序；输出前 4,000 B 逐位比较；evidence JSON/日志/sha256sums；失败写 `FROZEN.json`、不重试、不切换 variant；finally 清理远端目录。
- 新增 `tools/test_xmnpu_int8_full_device.py`：18/18 PASS（`tools/mlvenv/bin/python tools/test_xmnpu_int8_full_device.py`，约 67 s，含 guard 实测）。覆盖 pins、plan SHA/节点数、guard strict/no-waiver 计数、quant 冲突、`--check` 无 adb、`--run` 拒绝、runner flags/顺序、健康解析、冻结查找、golden IO、比较、成功/失败单次窗口流程。
- R2 runner 实际 SHA 为 `9c748699dc7ddff90302913b2cf1ed6a296e44893cc4576fbfd1e99d59e6ff1f`；lead 消息中的 `9c748699dc7ff903…` 少一个 `d`，脚本已按实际文件 pin。
- 当前 `--run` 实测（在 B6 修复前）：

```text
REFUSED: --run not executed; local preflight failed; no adb touched
 - QUANT_ELF_CONFLICT: ...
```

### 11.4 Go/No-Go 与窗口命令

- **历史 NO-GO（B6 未修复前）**：`--check` 与 `--run` 均拒绝；不得上真机。B6 修复后的当前结论见 §12。
- B6 修复后：更新 `VARIANTS` 的 plan SHA（以及如变更的 elem/ELF pin），重跑 `--check` 确认 `CHECK ... PASS`，再申请 shuffle 单帧窗口：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_int8_full_device.py --check \
  --plan-dir /tmp/kcrev_int8_recheck2
tools/mlvenv/bin/python tools/xmnpu_int8_full_device.py --run --confirm-window \
  --variant shuffle_int8 --plan-dir /tmp/kcrev_int8_recheck2
```

- 窗口顺序：先 shuffle（81,907 节点 / 28 段 / 0.987 GB buffer），PASS 后再 mobile（191,531 节点 / 64 段 / 3.039 GB buffer）。单次、持锁、timeout 300/600、健康前后、失败冻结、不重试；判读标准为输出前 4,000 B 与 golden 逐位一致、R2P 段数/健康正常、无 runner 残留。

### 11.5 残留风险

- B6 未修复前设备 flat 目录不可用；merged ELF 未复审。
- guard 不 pin plan 内容（§2.4），设备 gate 必须自己 pin plan/ELF/input/expected SHA；当前脚本已 pin，但 B6 修复后需更新。
- guard strict 的 PASS 依赖临时 elfroot 的 per-kernel 解析；设备 flat dir 与 guard 解析路径不同，不能把 guard PASS 当作 flat dir 可运行证明。
- 未触设备；R2 仅 1 帧；整图 int8 无真机证据；mobile 3.04 GB buffer 与 R2 2.17 GB 的差异需窗口监控。
- 未改 `tools/xmnpu_guard.py`、未登记、未 commit；`exactconv_int8.elf`/elem ELF 的 builder provenance 若未来变化需重新评估。

### 12.5 memplan repin 复审（18:30）

- 新 plan 重 pin 与独立复审见 `notes/xmnpu-guard-review-int8-full.md`；旧 B6 plan 已因 18:09 shuffle 窗口失败冻结，新 plan 不匹配该 FROZEN。

## 12. 18:05 B6 修复复审（当前结论）

### 12.1 B6 修复与 plan pin

- kc-ir 已把 plan 的 quant token 拆成两个可区分的 basename：`quant.elf`（`quant_u8`）与 `quant_stock.elf`（`Quant_Infloat_Scalefloat_Outuint8_t_Gen`）。B6 plan 已落到 `artifacts/xmnpu/int8_full/plans/{shuffle,mobile}/plan.xkg`；gate 脚本默认 `--plan-dir` 指向该目录。

| 模型 | plan 字节 | plan SHA256 | 节点 | quant.elf | quant_stock.elf | exactconv_int8.elf | elem ELF |
|---|---:|---|---:|---:|---:|---:|---:|
| shuffle | 42,095,110 | `384c8fdbb662a2bda80ad7b132740a701cce56fe0fd00528f0e13bd91144722d` | 81,907 | 19 | 439 | 665 | 3,595 |
| mobile | 102,266,855 | `64cec277d481f07241e83edf8843da26f4374ed8729d4ceb5a5aab35d72e3fa0` | 191,531 | 1 | 978 | 1,342 | 8,167 |

- 两个 plan 均不再引用裸 `exactconv.elf`；elem ELF 仍为 `elem_87a4f668.elf`（`021b58e9…`）与 `elem_5085be8a.elf`（`22f970a5…`），input/expected pin 未变。
- 两个 quant token 的 pin：`quant.elf` = `artifacts/xmnpu/kernels/quant.elf`（`cfe94bbb4c9d22dc1c2c4658f16116a6ad3f44e4b9c4243f6942b16d494c5ef6`）；`quant_stock.elf` = `artifacts/xmnpu/quantraw/quant.elf`（`7277158824abe5f1d9ebdf4fa25d6402e0fffc54156ef2425edd95c59707f9ac`）。

### 12.2 guard 与 gate 验证

- guard（`--elf-root` 为 flat 目录，同时含 `quant.elf` 与 `quant_stock.elf`）：

| 模型 | strict | errors | warnings | waived | `--no-waiver` errors |
|---|---|---:|---:|---:|---:|
| shuffle | **PASS** | 0 | 1 | 4604 | 4588 |
| mobile | **PASS** | 0 | 1 | 5651 | 5635 |

- `warnings=1` 仍为 `PLAN_LARGE_INSTANTIATE`；`--no-waiver` 的 policy findings 不阻断默认 waiver 的设备门禁。guard 已有 `quant_stock.elf` alias，B6 plan 无需新增登记；未改 `tools/xmnpu_guard.py`。
- `tools/xmnpu_int8_full_device.py` 已更新：`VARIANTS` 的 plan SHA/字节数、`QUANT_ELF_PINS`、flat `--elf-dir` 同时 stage 两个 quant token、缺失/错误 SHA/同名冲突 fail-closed、guard strict 始终运行、sha256sums 增加两个 quant token。
- `tools/test_xmnpu_int8_full_device.py` 已更新并实跑：**19/19 PASS**（67.609 s），覆盖 plan SHA/字节数、token 节点数、flat 双 quant token、旧单 token 缺 kernel、错误 SHA/缺失文件、`--check` 无 adb、`--run` 拒绝、guard strict/no-waiver 计数、runner flags/健康/冻结/单次窗口。
- `--check` 实跑（默认 `--plan-dir artifacts/xmnpu/int8_full/plans`）：

```text
GUARD shuffle_int8 strict=PASS errors=0 warnings=1 waived=4604 | no-waiver errors=4588
CHECK shuffle_int8 PASS
GUARD mobile_int8  strict=PASS errors=0 warnings=1 waived=5651 | no-waiver errors=5635
CHECK mobile_int8 PASS
```

### 12.3 Go/No-Go 与窗口命令

- **GO（仅离线 gate；真机窗口待 lead 批准）**：B6 已修复，`--check` 两模型 PASS，guard strict PASS；未执行 `--run`、未触设备。
- 建议先 shuffle 单帧（81,907 节点 / 28 段 / 0.987 GB buffer），PASS 后再 mobile（191,531 节点 / 64 段 / 3.039 GB buffer）。单次、持锁、timeout 300/600、健康前后、失败冻结、不重试；判读标准为输出前 4,000 B 与 golden 逐位一致、R2P 段数/健康正常、无 runner 残留。

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_int8_full_device.py --check
tools/mlvenv/bin/python tools/xmnpu_int8_full_device.py --run --confirm-window \
  --variant shuffle_int8
```

### 12.4 残留风险

- 未触设备；R2 仅 1 帧；整图 int8 仍无真机证据；mobile 3.04 GB buffer 与 R2 2.17 GB 的差异需窗口监控。
- guard 不 pin plan 内容；gate 脚本已 pin plan/ELF/input/expected SHA，B6 后需保持 pin 与 plan 同步。
- 设备 flat `--elf-dir` 现在同时含两个 quant token；guard strict 使用同一 flat 布局，但 guard PASS 仍不等价于设备运行证明。
- 未改 `tools/xmnpu_guard.py`、未登记、未 commit；`exactconv_int8.elf`/elem ELF 的 builder provenance 若未来变化需重新评估。
