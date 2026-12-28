# P2 row_fallback GC 离线闭环证据包（ice-p2-rowfallback，2026-12-28）

> 目的：按 `notes/xmnpu-p2-codegen-audit.md` §3.1，给出 row_fallback（per-row 单 pass 节点展开）从“独立 probe 真机 PASS”到“GC wrapper 证据映射” 的**离线可审查闭环包**。
> 
> 边界（本包遵守）：仅主机/离线；**不触设备/adb/su/NPU**；不 push；不改 `tools/xmnpu_lowering.py`、`tools/xmnpu_graph_compiler.py`、`tools/xmnpu_guard.py`、ELF/plan 生成逻辑或任何生产默认行为；不新增/重编 ELF；不改 guard SHA/阈值/waiver。当前状态为 **NOT RUN / 仅证据映射**（对 GC wrapper），不得宣称 device PASS。

## 1. 审计结论（基线）

- `notes/xmnpu-p2-codegen-audit.md` §3.1：GC 已接入 `row_fallback=True`（`tools/xmnpu_graph_compiler.py` `:988` 起逐行展开 + `subbuf` 行别名 + 串行边），但 `tools/xmnpu_guard.py` `:1105-1145` 的 GC wrapper 精确 SHA 仅为“device evidence mapping only (GC wrapper NOT RUN)”。probe 本体真机 PASS 不等于 GC wrapper 真机 PASS。
- 生成/契约入口：`tools/xmnpu_tileir_ops.py`（`ROW_FALLBACK_MAX_ROWS=512`、`_row_view_nd/node_rows/collect_funcs`）+ `tools/xmnpu_graph_compiler.py`（`TO.node_rows` + 依赖边/别名注册）。
- probe 生成器：`tools/xmnpu_p2_rowfallback.py`（固定 module `row_fallback_p2.mida`，每行独立单 pass、`rows=4,width=256,f32`，scalar/rowparam 两模式）。
- GC wrapper：由 `xmnpu_graph_compiler.compile_graph()` + `xmnpu_tileir.elf_bytes_for_funcs()` 生成（默认 module `tileir.mida`），**本包不重生入库，仅离线重编同配方做 SHA/字节比对**。

## 2. 映射/证据表

| 项 | GC wrapper（guard 精确 SHA） | 对应 probe kernel/plan（已真机） | 生成入口/配方 | 离线已验证 | 未验证（阻塞 device PASS） |
|---|---|---|---|---|---|
| scalar f32 rows=4,width=256（affine `a*p6+p7`，u32 params） | ELF `9028b0fa9509f2a37da2389824df9b2e499f8407c3bf16ba9fca87ac198583e7` (`tile_7c787be4d3bf.elf`，2472B，kernel `tile_7c787be4d3`，.k_text 1152B sha `24c51c9410…78e5`)；GC plan sha `7d992626ae5b853e62ddfed60a1bfda94034312ba981c5b978cc882e97f9726b`；guard `:1111-1112` 标注 “device evidence mapping only (GC wrapper NOT RUN)”，preflight/template-policy `tileir_pointwise_v1` PASS waived=11 | probe ELF `d356818794d4d176921dab6b953a794fae00ea3f86348543040986c5e927114c` (`artifacts/xmnpu/p2probes/row_affine_f32_w256.elf`，2480B，同 kernel/同 .k_text sha)；probe plan `artifacts/xmnpu/p2probes/pl1_row_scalar.xkg` sha `7aaf2bc9bf69d70cc9743ac32821b6d56a29e2ed04844cadd36aa856b812379d`；manifest `row_fallback.modes.scalar` + `device_results.scalar`：2026-12-22 09:51 单次 PASS，1024/1024 f32 bit-exact，out sha=`5dd41c78…4dd8`==expected，boot_id 同一、无重启 | GC：`compile_graph(ir{row_fallback:true,rows=4,width=256,f32,expr=a*p6+p7,p6=1.5,p7=-0.25})` → `TO.node_rows` 逐行展开 → `T.elf_bytes_for_funcs`（module 默认 `tileir.mida`）。Probe：`tools/xmnpu_p2_rowfallback.py --emit artifacts/xmnpu/p2probes`（module `row_fallback_p2.mida`） | 本地重编 GC 配方得到的 ELF/plan SHA 与冻结/guard 一致；GC wrapper 与 probe `.k_text/.k_abi/.k_info/.k_arg` 字节一致，仅 `.strtab/.symtab/e_shoff/文件大小` 因 module 名不同而不同（probe 大 8B）；plan 结构=4 行 node、3 条串行 edge、6 个 row subbuf（x/y 各 3）、每节点 dispatch=1 block=512 traversal=0 shared=0x20000、TMA `256,1,1` 行形。`test_xmnpu_tileir_rowfallback.py`、`test_xmnpu_p2_probes.py`、新一致性测试通过 | **GC wrapper ELF 本体未单独上机**；未验证 GC 生成的 plan（node id 为 `n0_tile_pointwise__r*`）与 probe plan（`row*`）在 runner 上的等价执行（仅 plan 结构/参数等价，非同 SHA）；未验证 xnnl runner 对该 GC plan+ELF 组合的真实加载/执行。 |
| rowparam f32 rows=4,width=256（`a*rowparam(0)+rowparam(1)`，p.bin 行别名） | ELF `c87ec5695e57978c930896f5e5c222276d983aad0ccb76e31184badef60051e9` (`tile_7148b066d648.elf`，2344B，kernel `tile_7148b066d6`，.k_text 1024B sha `c140847a42…9abb`)；GC plan sha `84d8f0491d95714534308c2b2ac2b3049a991045d4f3a759b56aed3ae4c1db30`；guard `:1113-1114` 同上 NOT RUN，template-policy `tileir_pointwise_v1_rowparam` PASS waived=13 | probe ELF `c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9` (`artifacts/xmnpu/p2probes/row_param_affine_f32_w256.elf`，2352B，同 kernel/同 .k_text sha)；probe plan `artifacts/xmnpu/p2probes/pl1_row_param.xkg` sha `f853111947ca9d935269d43f34661306d947420d4463187e322aa488092c6f95`；`p.bin` sha `f2341617…fd5e`；manifest device PASS 2026-12-22 09:53，1024/1024 bit-exact，out sha 同 `5dd41c78…4dd8` | GC：`compile_graph(ir{row_fallback:true,rows=4,width=256,f32,expr=a*rp(0)+rp(1),in=[x,p]})`。Probe：`xmnpu_p2_rowfallback.py` rowparam 模式，desc1 TMA fmt=3 box=2（2xf32 row params） | 同上：GC wrapper/probe `.k_text` 字节一致；plan 有 9 个 subbuf（x/y/p 各 3，p 行别名 8B）；每节点 3 个 TMA（x row、p row、y row）+ 3 个 u32(0)；一致性测试通过 | 同 scalar：GC wrapper 本体未上机；GC plan 与 probe plan 不同 SHA（节点命名/plan 头不同）但结构等价，需实机确认；rowparam 新形状/不同 kW 仍需各自 guard2+设备窗口。 |
| f16-in + f32-rowparam + u8-out rows=3,width=128（GC 集成覆盖；非 probe 真机形态） | ELF `170d58efa0102dded1311b322d3cd123ae572ca0f683ea38be0234debe3a11b8` (`tile_fc6903def60a.elf`，2472B，kernel `tile_fc6903def6`，.k_text 1152B sha `f27fd926a8…4ff9`)；GC plan sha `c4757c358984e6fc7843f29cea6385816f9cedbdd9234d17703e626dc6fb82de`；guard `:1115-1117` 标注 “device NOT RUN；plain --allow-waiver PASS but --template-policy still TEMPLATE_* (756/0c, d40/00 NOP, mixed load b4) exactly like c31; policy-only ISA_CTRL x2 + ISA_SYNC x11” | 无同形态 probe 设备 PASS 记录（guard 说明“kernel .k_text == reviewed c31 wide tile_755d2fda1724.elf 4d0c1f00…6969”，但该 c31 wide ELF 不在本 worktree `artifacts/` 内，无法本地再比对字节；仅以 guard 条目为证据线索） | GC：`compile_graph(ir{row_fallback:true,rows=3,width=128,f16->u8,expr=a*rp(0)+rp(1),in=[x,p]})` | 本地重编 SHA 与冻结/guard 一致；plan 结构=3 行 node、2 条串行 edge、6 个 subbuf（x 256B/行、p 8B/行、y 128B/行）；dispatch=1/block=512/traversal=0/shared=0x20000；`test_xmnpu_tileir_rowfallback.py` 覆盖该形态本地解释器 bit-exact | **device NOT RUN**；`--template-policy` 仍 TEMPLATE_*（与 c31 同类边界，非 tileir_pointwise_v1_rowparam 模板可接受形态）；无 probe 真机映射；不得宣称可上机。 |

## 3. 不变式（代码+测试共同约束）

来自 `tools/xmnpu_tileir_ops.py` / `tools/xmnpu_graph_compiler.py` / `tools/test_xmnpu_tileir_rowfallback.py`：

- 仅 `row_fallback: True` 显式 opt-in；仅 `tile_pointwise` v1；`rows` 必须显式且 `2 <= rows <= ROW_FALLBACK_MAX_ROWS(512)`；`width` 1..512；行步幅必须等于 width（紧凑行）；`n` 若给定必须等于 `rows*width`。
- 每行展开为独立单 pass 节点：`dispatch=1`，`block=512`，`traversal=0`，`shared=0x20000`；TMA P1/P2/P3 的行维为 1（`width,1,1`）。
- 行别名：r==0 直接用父缓冲；r>=1 使用 `subbuf <nid>__r{r}_{a|b|p|c} <parent> <off_bytes> <row_bytes>`，父缓冲只登记一次（GC `add_buf` 只看 row0 的 cfg 父字节数）。串行边 `r -> r+1`，输入生产者边只连 row0。
- rowparam：`p` desc1 使用 `fmt=3`、`kW` box、行别名大小 `kW*4`；参数槽按 node 自身 params（scalar 可逐行不同 u32；rowparam 走 p buffer）。
- 负例（本地测试已覆盖）：rows==1/缺省/>512、width>512/不合法、stride!=width、n 不匹配、`row_tiles`/`row_params`、非 tile_pointwise、直接 `node_node/node_nodes` 处理 row_fallback、非 16B 对齐行别名（E_ROW_ALIGN）、默认路径不变。

## 4. 离线预检命令（本次实际执行）

在 worktree 根目录执行（不触设备）：

```bash
# 语法检查
tools/mlvenv/bin/python -m py_compile tools/xmnpu_tileir_ops.py tools/xmnpu_graph_compiler.py tools/xmnpu_guard.py

# 定向回归
tools/mlvenv/bin/python tools/test_xmnpu_tileir_rowfallback.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_probes.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_rowfallback_gc_evidence.py

# 本地 QA（可能受主机夹具/数据集缺失影响，需如实记录）
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

结果见“执行记录”章节。

## 5. 若将来获批单窗（模板；现在不运行）

> 前置条件（全部满足才可申请单窗）：
> 1. 用户明确批准**单次**设备窗口；设备在线、`su -c id` 确认 root；同一时间无其他 NPU 任务。
> 2. 仅使用已入册精确 SHA 的 ELF/plan（本包 GC wrapper SHA 已在 guard 白名单，但 guard 注记仍是 NOT RUN；若要把“映射”升级为“wrapper 真机 PASS”，必须在同一窗口跑 GC wrapper 对应 plan 并记录证据，再由后续任务更新 guard 注记/SHA 状态）。
> 3. 先离线 preflight PASS；真机持 `.devlock` flock + `timeout`；单次执行；异常立即停机离线分析。
> 4. 不重编/不改 ELF/plan/guard；不 push；不跑批量试错。

模板命令（**不要现在执行**，仅供获批后人工/受控窗口使用）：

```bash
# A. 离线 preflight（必须先 PASS）
tools/mlvenv/bin/python tools/xmnpu_guard.py --elf artifacts/xmnpu/p2probes/row_affine_f32_w256.elf --allow-waiver --template-policy
tools/mlvenv/bin/python tools/xmnpu_guard.py --elf artifacts/xmnpu/p2probes/row_param_affine_f32_w256.elf --allow-waiver --template-policy

# B. GC wrapper 计划（需先在受控临时目录生成 plan/ELF/recipe，不入库，不覆盖 artifacts）：
#    TMPDIR=/vol1/1000/DeepSeek\ 工作区/xmnpu_worktrees/.tmp_ice_p2_rowfallback
#    tools/mlvenv/bin/python -c '... compile_graph(row_fallback case) ...'  # 仅生成到 /tmp 或 worktree .tmp
#    tools/mlvenv/bin/python tools/xmnpu_guard.py --elf <tmp>/tile_7c787be4d3bf.elf --allow-waiver --template-policy
#    tools/mlvenv/bin/python tools/xmnpu_guard.py --elf <tmp>/tile_7148b066d648.elf --allow-waiver --template-policy

# C. 设备单窗（获批后才可执行；示意，需按 tools/xmnpu_runner.py / notes 现有流程）
# adb connect <device>
# adb shell "su -c 'id'"
# adb push <elf/plan/input> /data/local/tmp/fsr4_npu/
# adb shell "su -c 'cd /data/local/tmp/fsr4_npu && flock -w 60 .devlock timeout 30 ./xmnpu_runner --plan <plan> --in ... --out ...'"
# adb pull /data/local/tmp/fsr4_npu/<out> <local_evidence>
# sha256sum <local_evidence>  # 与 expected 比对
```

预期证据（若执行）：boot_id 前后一致、无重启、StreamSync/DeviceSync=0、输出与本地 expected bit-exact、保存 log/out/sha256/uptime/plan/elf 指纹。

## 6. 仍缺的 guard/真机证据与风险

- **GC wrapper 本体未真机**：scalar/rowparam 两个 GC wrapper ELF 虽与 device-PASS probe 的 `.k_text` 字节一致，但文件 SHA 不同（module 名导致 `.strtab/.symtab/e_shoff` 不同），且 GC plan 节点命名/plan SHA 与 probe plan 不同。guard 已精确入册但明确写 “NOT RUN / device evidence mapping only”。升级为 PASS 需要 GC wrapper+GC plan 的真实单窗证据。
- **f16u8 rowparam wrapper 无真机、模板策略不通过**：`170d58ef…` 仅 allow-waiver PASS；`--template-policy` 仍 TEMPLATE_*（guard 说明与 c31 wide 同类）。不可作为“可上机”项。
- **模板策略覆盖缺口**：当前依赖精确 SHA 入册 + waiver（ISA_CTRL_UNVERIFIED d4c/06、ISA_SYNC_UNVERIFIED）。未形成通用 row_fallback 模板契约；新形状/新 dtype 组合会生成新 SHA，必须重新 guard2 审查+入册。
- **形状/语义边界**：仅 tile_pointwise v1、紧凑行 stride==width、width<=512、rows<=512；不支持 row_tiles/row_params 旧字段、非 pointwise、非 16B 对齐行偏移。大 rows 会生成大量节点/子缓冲（图级展开，非原生循环）。
- **P-L1 multi-pass 失败背景仍成立**：row_fallback 是绕开单核多 pass 的回退路线；不能把 per-row PASS 外推为 multi-pass 修复。
- **证据缺口**：本 worktree 无 c31 wide `4d0c1f00…6969` ELF 实体文件，f16u8 的 “.k_text == reviewed c31 wide” 只能引用 guard 文本，无法本地字节复核。

## 7. 执行记录（本次离线）

- `py_compile`：通过（`xmnpu_tileir_ops.py`、`xmnpu_graph_compiler.py`、`xmnpu_guard.py`）。
- `tools/test_xmnpu_tileir_rowfallback.py`：16/16 PASS。
- `tools/test_xmnpu_p2_probes.py`：55/55 PASS（默认本地；未触设备）。
- `tools/test_xmnpu_p2_rowfallback_gc_evidence.py`（新增）：23/23 PASS（3 cases，离线重编 SHA/plan 结构/guard 注记/probe .k_text 映射）。
- `artifacts/xmnpu/qa/run_local_tests.py`：**首次运行 25/26 PASS，1 FAIL（环境缺口）**。失败项 `fsr402_full`（exit=2）不是 row_fallback 回归，而是缺少本机样本目录 `artifacts/fsr4_real_capture/r1080`（日志：`[skip-shape] no real inputs for 1920x1080 under .../artifacts/fsr4_real_capture` 后 argparse 报 `--compare-max-abs is required`）。在提供只读夹具链接后同命令复跑 **26/26 PASS**（证据见下）。

QA 证据（复跑后）：

```text
[PASS] fsr402_full          rc=0       2.43s
...
SUMMARY 26/26 PASS, total 14.1s
```

首次失败尾部（环境缺口）：

```text
[skip-shape] no real inputs for 1920x1080 under /vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_p2_rowfallback/artifacts/fsr4_real_capture
...
test_xmnpu_fsr402_full.py: error: --compare-max-abs is required (or pass --allow-diff-report to write a local artifact)
```

## 8. 变更清单（本任务）

- 新增：`notes/xmnpu-p2-rowfallback-closure.md`（本证据包）
- 新增：`tools/test_xmnpu_p2_rowfallback_gc_evidence.py`（离线一致性检查，不触设备）
- 未修改：`tools/xmnpu_lowering.py`、`tools/xmnpu_graph_compiler.py`、`tools/xmnpu_guard.py`、ELF/plan 生成逻辑、guard 白名单/阈值/waiver、任何生产默认行为。
