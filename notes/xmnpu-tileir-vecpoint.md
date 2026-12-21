# TileIR 固定 512-lane f32 pointwise 内核（task-74 Phase1）— large `fma_f32` / `scale_f32` 路由

> 2026-12-22 04:05（kc-asm）。状态：**Phase1 已落盘并本地验证 PASS；真机待 kc-guard task-76 入册 + lead 队列；Phase2 暂缓**。
> 范围：不新增/修改内核 ISA/TMA 语义，只复用已验证的 TileIR v1 pointwise 固定 ELF 配方；共享文件只在 `tools/xmnpu_graph_compiler.py` 加一处路由 hunk。

## 1. 背景与目标

googlenet 旧计划中 LRN 由大量 `fma_f32` 标量节点构成（单节点 len 最高 262080；`fmaF32Kernel` 内核内循环为每元素 1 次迭代 + 3 次 SYNC，单段 288 个节点合计 ~57.8M 次迭代），真机 `StreamSync=10` 超时。此前 `fma_f32` / `scale_f32` 节点统一降级到 `asm_param.elf` 的逐元素标量内核（`fmaF32Kernel` / `scaleF32U64Kernel`）。Phase1 的目标是把大长度（`len > 4096`）的这两个节点无行为变化地改走 **固定 512-lane TileIR v1 pointwise ELF**：
- 无需新 ISA 配方，无内核内循环：每行 512 元素，TMA P1/P2/P3 三描述符；`dispatch=R=ceil(L/512)`（plan 级行带，不超 65535）；
- 保持与 `GC.interpret` 逐位一致（含 -0、Inf、NaN、subnormal），并保持小节点原路径不变；
- 路由只作用于 `fma_f32` / `scale_f32`，不碰 `elem_affine_f32` 等其它路径（Phase2 另做）。

## 2. 交付物

| 文件 | 说明 |
|---|---|
| `tools/xmnpu_kernels_vecpoint.py` | fix-point ELF 定义模块：`build_info()` / `build_elf()` / `verify_file()` / `route_geometry()` / `should_route()`；`ELF_NAME="tile_pointwise_f32.elf"`，`THRESHOLD=4096`，`MAX_ROWS=65535` |
| `artifacts/xmnpu/kernels/tile_pointwise_f32.elf` | 3936 B；SHA256 `192de77ff9f2509bf8570653a846f87ff57660a6ed2562672e9bbea93ee34cfb`；2 个固定内核（见 §3），待 kc-guard task-76 入册 |
| `tools/xmnpu_graph_compiler.py` | 最小 hunk：import `xmnpu_kernels_vecpoint as VP`；在 `compile_graph` 的 `TILE_OPS` 分支前对 `fma_f32`/`scale_f32` 且 `len>4096` 走 `VP` 固定 ELF，`len<=0` 显式报错；`interpret` 不改 |
| `tools/test_xmnpu_vecpoint.py` | builder/字节一致性、GC 路由与 interpret 位精确、特殊值、混合图、拒绝用例、guard template contract 共 6 组本地测试 |
| `notes/xmnpu-tileir-vecpoint.md` | 本笔记 |

依赖：现有 `tools/xmnpu_tileir.py` 的 TileIR v1 表达/ELF 生成、`xmnpu_tileir_ops.canonical_func_key` 的表达式规范哈希、`xmnpu_asm.py` 与 `xmnpu_elf.py`；没有新增 ISA 假设。

## 3. 固定 ELF 与内核契约

按 TileIR v1 pointwise 模板生成，表达式分别为：

| kernel 名（canonical expr key 前 12 位） | 语义 | 表达式 | 说明 |
|---|---|---|---|
| `tile_6d9f40a85c` | `fma_f32` | `add(mul(a,p6),p7)` → 两次 f32 舍入（先乘后加） | `p6`=scale u32 bits，`p7`=bias u32 bits；与旧 `fmaF32Kernel` 的 `round32(round32(a*scale)+bias)` 完全一致 |
| `tile_ed0fe47577` | `scale_f32` | `mul(a,p6)` | 仅乘、不写 `+0`，以保持 `-0.0` 的符号位（不能复用 bias=0 的 affine：IEEE `-0 + +0 = +0` 会改变显式 -0 的位型） |

ELF 元数据：
- `.k_text.tile_6d9f40a85c` = 1152 B（含 128 B 对齐 NOP 尾；130 words），`.k_text.tile_ed0fe47577` = 1024 B（125 words + NOP 对齐）；
- `.k_abi` 相同：`201000013026000018000000`（sreg 16 / vreg 16 / dsmem 0 / control 0x2630 / mode 0x18）；
- `.k_info`：`000000000000000007000000`（grid=(0,0,0), block=(0,0,0), flags=7；实际 `block=512 dispatch=R traversal=0` 由 plan 行给出）；
- `.k_arg`：`000302030403060207020802` = 3 个 TMA 描述符 + 3 个 `u32`（p6/p7/保留 0，p6/p7 均为 `arg=u32:<bits>` 直接常量）；
- 反汇结构：prologue 保存 s6/s7 并清零；主体单行 512 lane；TMA a 读取 `a`、`b` 恒为 dummy；store `c`；两次 f32 ALU + CVT 常量转换（`p6`/`p7` 由 u32 bits 转 f32，按 TileIR v1 既有配方）。

TMA 描述符（GC 按 TileIR v1 `node_nodes` 的固定布局生成，`R=ceil(L/512)`）：
- desc0（P1）= `{512, R, 1}`，desc1（P2，dummy 复用 a）= `{512, R, 1, 1}`，desc2（P3 输出）= `{512, 1, 1, 1}`；
- args：`arg=tma:<in>:3:0:<P1:P2:P3>`、`arg=tma:<in>:3:1:<...>`、`arg=tma:<out>:3:2:<...>`、`arg=u32:<scale_bits>`、`arg=u32:<bias_bits or 0>`、`arg=u32:0`；
- 节点 `extra="block=512 dispatch=R traversal=0 shared=0x20000"`。
- 缓冲区按完整 `R*512` 行分配：`buf ... = R*512*4 bytes`（读/写均足够，尾 lane 的 TMA 读取可能越过 L*4 但位于缓冲区/zero 初始化的 padding 内；最后一行写回覆盖完整 `R*512*4`，但输出语义只取前 `L*4`；GC 对 `in` 的 `add_buf(..., "zero")` 与 `out` 的 `"out"` 初始化与 TileIR 路径一致）。*注：实际 `GC` 对输入保留原有尺寸较大者（如 `len*4+4096`），输出通常为 `R*512*4`；均为 `>= R*512*4`。*

语义：
- `scale_f32`: `out[i] = f32(f32(a[i]) * scale)`，无 `+0`；保留 `-0.0`/NaN/Inf 位型（按硬件 f32 round-to-nearest-even 与 TileIR 已验证行为）。
- `fma_f32`: `out[i] = f32(f32(a[i]) * scale + bias)`（严格两次 f32 舍入，非 fused）。
- `L = len`；`R = (L + 511)//512`；要求 `L > 0` 且 `R <= 65535`（否则显式 `SystemExit`，`inline len<=0: invalid len` / `R>65535` 在 `route_geometry` 报 `ValueError`，GC 转为 `SystemExit`）。
- 小节点 `len <= 4096`（含 4096）**保持原路径**：`asm_param.elf` 的 `fmaF32Kernel` / `scaleF32U64Kernel`，`arg=ptr:...`、`arg=u64:<len>`、`arg=u64:<scale_bits>`（fma 另 `arg=u64:<bias_bits>`），不产生新 ELF 节点。

## 4. GC 路由实现摘要（`tools/xmnpu_graph_compiler.py`）

- 顶部：`import xmnpu_kernels_vecpoint as VP`（在 `xmnpu_ops` 后）。
- `compile_graph` 节点循环中，`if op in ("fma_f32","scale_f32")` 先检查 `len<=0` → `SystemExit`；`len > VP.THRESHOLD (4096)` 时：
  - `R, need = VP.route_geometry(L)`；`add_buf(in_name, need, "zero")`；`add_buf(out, need, "out")`；
  - `scale_bits = int(np.float32(nd.get("scale",1.0)).view(np.uint32))`；fma 另取 `bias_bits`；
  - 生成 3 TMA args + 3 u32 args；节点 `elf="tile_pointwise_f32.elf"`、`kernel=VP.KERNEL_AFFINE/VP.KERNEL_SCALE`、`op/in_name/out/length/R/dtype=f32/extra=...`；保持原 producer 依赖边与 `producers[out]=nid` 拓扑逻辑；
  - `continue` 后续原 `OPS`/`TILE_OPS` 不再处理该节点。
- `interpret(ir, comp)` 不读取新节点字段，仍用 `fma_f32`/`scale_f32` 原 IR 语义（`r=(a*sc).astype(f32)+bi` 或 `r=(a*sc).astype(f32)`），因此本地/参考口径不变；测试用它做位精确对拍。
- Phase2（未做）：不将 `elem_affine_f32` / `elem_mul_f32` 的大节点改到 `tile_pointwise_f32.elf`；`elem_*.elf` 的 a*0 有限输入限制仍存在，不影响本路由。`fma_f32`/`scale_f32` 小节点、`clamp_fma_f32` 等路径也不变。

## 5. 本地测试与回归证据（2026-12-22 03:46–04:04）

1. 新测试：
```bash
tools/mlvenv/bin/python tools/test_xmnpu_vecpoint.py
```
输出：`builder` / `plan+interpret` / `specials` / `mixed_graph` / `rejections` / `guard_template` 全部 **PASS**，`xmnpu_vecpoint tests: ALL PASS`。
   - `builder`：模块构建字节与落盘 ELF 逐字节一致；SHA 与 2 个 kernel 的 `.k_text/.k_abi/.k_info/.k_arg` 校验；`should_route` / `route_geometry` 边界（4096→False，4097→R=9，need=18432；512*65535 合法；R=65536/0 抛 ValueError）。
   - `plan+interpret`：L=4097/4500/10000/100352，fma 与 scale 接受计划节点、buffer 大小 ≥ `need`、尾 lane 输入/输出 sentinel 0x55、前 L*4 字节与 numpy 参考 bit-exact。
   - `specials`：±0.0、±Inf、NaN、subnormal、±max 等特殊值在 fma/scale（含 scale=0/1/-1、bias=0/±0）与参考按 uint32 位型比较；显式验证 `scale_f32` 保留 `-0.0`。
   - `mixed_graph`：小 fma len=4096 仍 `asm_param.elf/fmaF32Kernel`；scale len=5000 与 fma len=4097 走 `tile_pointwise_f32.elf` 两 kernel，三者 interpret 位精确。
   - `rejections`：`route_geometry(0)`、GC `len<=0`（`invalid len`）、GC R>65535 均明确报错（不分配巨型 buffer）。
   - `guard_template`：`xmnpu_guard.py template --contract tileir_pointwise_v1 --summary artifacts/xmnpu/kernels/tile_pointwise_f32.elf` → **PASS**（waived=22；contract 与 sha 入册分开，入册待 task-76）。
2. 既有回归：
   - `tools/test_xmnpu_lowering.py`：**99 passed, 0 failed**
   - `tools/test_xmnpu_compile.py`：**17 passed, 0 failed**
   - `artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS**（36.3 s）
   - `tools/test_xmnpu_ops_kernels.py`：**8/8 operator groups PASS**（22 rejection cases OK）
   - `tools/test_xmnpu_guard.py`：**90 tests, 0 failures/errors -> PASS**
3. 重编模型与 plan SHA 对比（`--dry-run --models all --work-root /tmp/kc_asm_task74_all --no-report`）：
   - 15 个可编译模型全部重新生成 plan（另 3 个原有限制：`mobilenetv2_int8` E_UNSUPPORTED_OP、`shufflenetv2_int8` E_DTYPE、`tinyyolov3` E_ATTR_VALUE Loop，非本次改动导致）；
   - **只有 densenet121 的 plan SHA 改变**：旧 `1972129af7f5d9d6…` → 新 `0ab231787ced57375f9404ec5599e8f1c8709469e9b8b4c6611d32e5b0feb7c6`；
     diff（`/tmp/xmnpu_conv2_work/sha_densenet121/plan.xkg` → `/tmp/xmnpu_conv2_work/t74_densenet_local/plan.xkg`）**只有 3 个 scale 节点 + 6 个对应输出 buffer 大小**：
     - `n551_scale_f32` len 100352（u64:100352）→ `tile_pointwise_f32.elf / tile_ed0fe47577`，`TMA 512,196,...`，dispatch 196；
     - `n891_scale_f32` len 50176 → R=98，dispatch 98；
     - `n1501_scale_f32` len 25088 → R=49，dispatch 49；
     - 对应 6 个 buffer（`v_pool{2,3,4}_1__pool{475,798,1395}_{acc3,scaled}`）从 `len*4+4096`（405504/204800/104448）缩为 `R*512*4`（401408/200704/100352）；再无其它行变化。
   - 其它可编译模型 SHA 与现有基线一致（`/tmp/xmnpu_conv2_work/sha_*` 或 `/tmp/xmnpu_m1_queue_0301` 的 pre plan 或 `/tmp/kc_ir_t73_all`）：candy `b17438ef…`、efficientnet_lite4 `38d3cee1…`、emotion_ferplus `feb34737…`、googlenet `0fd768a7…`（queue pre，24 个小型 fma 不变）、inceptionv1 `92381185…`、mnist `5c650c47…`、mobilenetv2 `04a6102f…`、mosaic `d47526af…`、resnet18_v2 `1c7db427…`、shufflenetv2 `dca6d03b…`、squeezenet11 `8629fa11…`、super_resolution `baa80427…`、tinyyolov2 `ba3db60e…`、ultraface_rfb320 `cfb7fb4f…`。
   - densenet121 本地对比（`/tmp/xmnpu_conv2_work/t74_densenet_local/report.json`）：`local_pass=true`（`pass_atol_rtol=true`, max_abs=0.021592, fail_count=0）；guard preflight 暂 `E_GUARD_PREFLIGHT`（新 ELF 未入册导致 `ISA_CTRL_UNVERIFIED x8 + ISA_SYNC_UNVERIFIED x36`），**待 kc-guard task-76 入册后可重跑 local-only/真机**。

## 6. 限制与未决

- **真机未执行**：按纪律先本地；`tile_pointwise_f32.elf` 需 kc-guard task-76 入册后，随 densenet121 真机队列统一验证（持 `.devlock`、timeout、先本地）。
- **Phase2 暂缓**：`elem_affine_f32`/`elem_mul_f32` 大节点仍走 `elem_*.elf`（per-op canonical ELF 或每图 ELF），不路由到本固定 ELF；`clamp_fma_f32`、`div_bcast` 等保持原实现。后续如做，需单独审 a*0/有限性语义与 plan SHA 清单。
- **阈值**：4096 元素；`len<=4096` 旧标量路径不变（这样 1000/4096 小型 LRN/BN/scale 节点/短链仍保持已知开销与行为）。`R>65535` 或 `len<=0` 显式报错；超大 `len` 还需注意 plan 单节点 `R*512*4` buffer。
- **Bit-exact 证据边界**：`tile_pointwise_f32.elf` 的 TileIR v1 指令结构/ELF 元数据已在本地与 guard template 验证；同配方 TileIR v1 pointwise 内核此前真机 15/15 PASS（`notes/xmnpu-tileir.md`/`xmnpu-tileir-ops.md`），但本 ELF 的实际 device 运行结果仍待队列验证；`fma`/`scale` 的 f32 舍入语义与 `GC.interpret` 本地对拍全部按 bit 比较。
- **densenet121 guard 阻断**：入册前预计仍报 `E_GUARD_PREFLIGHT`（4 errors，总共 44 waivered findings）；入册后应再跑 `xmnpu_e2e_model.py --models densenet121 --local-only` 与 device 队列。
- `test_xmnpu_vecpoint.py` 在特殊值 `NaN/Inf` 乘加时会打印 NumPy RuntimeWarning（`invalid value encountered in multiply`），不影响位精确断言。
- 旧 googlenet `efade609` plan（含 288 个 200704/262080/77952 len LRN fma）不在当前 `0fd768a7` 基线内；如仍需支持旧 plan，重编即可让大 fma 走新路由（288 个节点），但当前验证只覆盖现行模型输出。

## 7. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_vecpoint.py                 # 6 组全 PASS
tools/mlvenv/bin/python tools/xmnpu_guard.py template \
  --contract tileir_pointwise_v1 \
  --summary artifacts/xmnpu/kernels/tile_pointwise_f32.elf            # PASS (waived=22)
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py                  # 99 passed
tools/mlvenv/bin/python tools/test_xmnpu_compile.py                   # 17 passed
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py         # 26/26 PASS
tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models all --dry-run \
  --work-root /tmp/kc_asm_task74_all --no-report                      # 15 可编译，计划 SHA 对比见 §5.3
```
真机（待 lead 放行 + kc-guard 入册后，由队列统一执行；不要单独绕过锁）：
```bash
tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models densenet121 --local-only
# 设备段由 lead/kc-model 的队列脚本执行（.devlock + timeout 15s + guard preflight 通过）
```
