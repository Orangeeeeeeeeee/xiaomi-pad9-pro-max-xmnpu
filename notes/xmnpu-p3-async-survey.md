# P3 异步/流水/常驻 runner 差距调查与主机可验证增量设计

结论先行：当前仓库 async 0/5 的主因不是“没有原型”，而是已有成果分散在 FSR4 专用 C++
异步/零拷贝流水线与 kgraph runner 的 opt-in 复用路径中，尚未抽象为通用图编译器/runner
的常驻、双缓冲、权重常驻、零拷贝与自动调优。主机/离线可先做 runner 命令与分段/句柄预算
校验、IO cache host planner、帧 manifest 与 mock 生命周期测试；设备/ISA 依赖部分必须保留
真机窗口与 guard/preflight 门禁，不能伪造性能。

## 1. 支持矩阵（证据）

| 能力 | 状态 | 证据 |
|---|---|---|
| 通用图编译/plan 生成 | 已有 | `tools/xmnpu_compile.py:139,230-285` plan 分段；`tools/xmnpu_e2e_model.py:2528,2608` 自动 split |
| 单次 instantiate 安全上限 | 已有经验边界 | `notes/xmnpu-runner.md` §7081 节点/1.62MB argbytes；`tools/xmnpu_guard.py` >4096 WARN，>7081 明确超限 |
| 单 kernel raw runner | 已有 | `tools/npu/src/xmnpu_elf_run.cpp`；`notes/xmnpu-runner.md` ABI/TMA 说明 |
| 常驻 buffers/modules，每帧重建 graph/exec | 已有 opt-in | `notes/xmnpu-p3-runner-r1.md` §4.7 R2 `--reuse-stream`；1080p 14/14 逐位一致 |
| 多帧 `--frames/--frame-seed` | 已有 opt-in | `notes/xmnpu-p3-runner-r1.md` §4.8/§4.10；3 帧 1080p PASS |
| 子图复用 `--reuse-subgraph` | 已有但 opt-in | §4.14-§4.16；barrier + cache flush 修复后 1080p 14/14 PASS |
| 常驻 graph/exec (R1) | 原型/失败 | §4.1-§4.3：seg3 instantiate SIGABRT/SIGSEGV，handle 累积 |
| FSR4 GPU/NPU 异步流水线 | 已有 FSR4 专用 | `notes/o3-npu-async-pipeline.md`：V5 稳态 ~24-27ms，GPU pre/post 重叠 |
| FSR4 零拷贝 dmabuf | 已有 FSR4 专用 | `notes/o3-npu-async-zc.md`：双 arena，xfg7f 23.0→19.3ms |
| IO cache / pool-in-files / pull-tar | 原型/FSR4 路径 | `tools/xmnpu_fsr402_full.py:1852,1913,2022,2046,2136-2215` |
| 设备队列/快照/健康检查 | 已有 | `tools/xmnpu_p3_queue.py`；`notes/xmnpu-p3-device-queue.md` 12/12 PASS |
| 自动分段 | 已有主机侧 | `tools/xmnpu_compile.py:139-285`；`tools/xmnpu_e2e_model.py:2528,2608` |
| 通用权重常驻/双缓冲/runner 常驻 | 缺失 | roadmap P3 §66-73；runner note 未提供通用 weights residency |
| 自动调优 | 缺失/局部 | roadmap P3 §73；无通用 tile/chunk 搜索表证据 |

## 2. 已有 vs 缺失

- 已有：R2/R2M 是当前安全默认；R1c barrier+flush 证明 subgraph 可用；FSR4 async/zc 提供性能上限与正确性证据。
- 缺失：通用 runner 对权重/常量驻留、输入零拷贝、双缓冲、流水调度；自动调优；1080p 以外模型/形状系统验证；设备 ABI 证据（handle 上限、cache flush 模板、dmabuf import）尚未进入通用 runner。
- 风险：R1 常驻 exec 会撞 handle 上限；R1c 子图每节点 barrier/cache flush 增加 IB；async/zc 是 FSR4 专用 C++，不是 ONNX 图编译器产物；IO cache 只在 FSR4 full 路径验证。

## 3. 分阶段方案

### Phase A：主机/离线可验证（不触设备）

1. Runner 命令/分段/句柄预算预检器（新模块优先）
   - 输入：plan.xkg/compile report、split_nodes、frames。
   - 输出：segment 列表、arg-bytes、handle budget、runner command、`--out-file {frame}` 模板。
   - 验收：host mock 100%；与 `plan_segmentation` 一致；预算超限时 rc=12 语义。
2. 帧 manifest 与 seeded 输入校验器
   - 复用 `--frame-seed` 算法，生成每帧 expected input hash/size，校验 `--out-file` 路径模板。
   - 验收：N=2/3 mock test，缺帧/路径错误 fail-closed。
3. IO cache host planner 独立化
   - 从 `xmnpu_fsr402_full.py` 提取 `_cache_plan`/`_extract_output_tar` 为可复用 host 模块，保留 device access false。
   - 验收：content dedup、corrupt tar、missing member 全 fail-closed。
4. Runner 生命周期 mock 测试扩展
   - 覆盖 `--frames`、R2P markers、teardown、预算拒绝、launch/instantiate 失败清理。
   - 验收：`tools/test_xmnpu_kgraph_runner_cli.py` 全绿，不触 adb。

### Phase B：需真机窗口/ISA 证据

1. 通用 runner 常驻 graph 定义实验
   - 先 64x40/小模型，逐步到 1080p；必须 guard/preflight/持锁/timeout。
   - 验收：输出逐位一致、handle 不泄漏、postcheck/boot_id 不变。
2. 权重常驻与双缓冲
   - 需要 plan 中 weights/const 的 liveness 与 memplan 协同；先在 memplan 允许的只读缓冲上验证。
   - 验收：内存下降且 correctness 逐位一致。
3. 零拷贝输入/输出
   - 复用 dmabuf import 证据；需要 Vulkan descriptor 与 runner 同步点；先 FSR4 runner，再通用。
   - 验收：GPU/NPU copy 计时下降，无 dirty cache；md5 一致。
4. 自动调优
   - 需设备 perf 数据；先离线小表与 host cost model，再真机校准。

## 4. 风险与待设备项

- 不能绕过 guard/preflight/设备锁；所有真机实验单窗、持锁、timeout、失败即停。
- handle 上限 ~32768 与 arg-bytes 1.62MB 是经验边界，节点数不是唯一资源。
- cache flush 模板 `l1c=4,l2c=2,type=20` 来自 xnrt/libxnumd 反汇编，换驱动需重验。
- dmabuf import 依赖 `flags=5` arena 与 Vulkan type 14；CPU 不得留下 dirty cache 行。
- 性能数据必须标注 GPU/NPU 频点、steady 公式、帧0 排除；不得伪造。

## 5. 本轮已做 / 未做

- 已做：只读盘点、证据收集、报告落盘；未修改仓库、未触设备、未提交。
- 未做：未实现新 host 模块（按任务“可选”保留设计）；未跑真机；未更新 SDK/notes 状态。
- 建议下一步：先实现 Phase A.1 的 runner preflight host 模块与 mock 测试，再申请 Phase B.1 小模型窗口。

## 6. 复现/参考命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py
tools/mlvenv/bin/python tools/xmnpu_compile.py ... --split-nodes 3000 --no-inspect
tools/mlvenv/bin/python tools/xmnpu_p3_queue.py --dry-run ...
```

## 7. Phase A.1 主机增量（2026-12-25）

- 新增 `tools/xmnpu_runner_preflight.py`：host-only runner 预检，不触设备/adb/NPU/ELF。
  - 输入：plan 文本、compiled/report dict、`.xkg`/JSON 文件路径。
  - 复用 `xmnpu_compile.compute_plan_segmentation`，输出 `segments`、arg-bytes、handle budget、
    `runner_argv`/`runner_command`（含 `--out-file ...{frame}` 模板）。
  - handle budget 镜像 runner `reuse_handle_preflight`：graph 模式 `seg_len*4+16`，
    subgraph 模式 `64`；预算超限 `rc=12`、`ok=false`；未提供设备 fd 数时 `not_checked`，
    不伪装成 0。
  - 支持 `--frames/--frame-seed`、`--reuse-stream/--reuse-subgraph` 互斥校验、
    in/out 文件规格、rlimit 预算。
- 新增 `tools/test_xmnpu_runner_preflight.py`：14 项 host mock/CLI 测试，覆盖小图、强制分段、
  与 compile segmentation 一致性、预算超限/未检查、subgraph 预算、rlimit、非法参数、
  互斥、文件/dict/JSON 输入、输出模板、CLI JSON 与退出码 12。
- 限制：不执行 runner、不验证设备 handle 上限；预算仍为估算，需 caller 提供设备 fd 数；
  默认不改变 runner 行为，所有 reuse 模式仍 opt-in。

### 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python -m py_compile tools/xmnpu_runner_preflight.py tools/test_xmnpu_runner_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_runner_preflight.py
```

## 8. Phase A.2 主机增量（2026-12-25）

- 新增 `tools/xmnpu_frame_manifest.py`：host-only 帧 manifest 与 seeded 输入校验。
  - 复用 runner 的 splitmix64 重写算法（`load_in_files_frame_seeded`）与测试参考
    `seeded_in_bytes`，生成每帧 `expected_sha256`/`effective_size`。
  - 校验帧数、帧列表连续性、in-file 重复名、out-file 重复名/解析路径冲突、
    `frames>1` 时 `{frame}` 模板、非法模板、缺失输入文件、空/非法参数；fail-closed。
  - 支持 buffer size 最小值、unseeded 原始文件 hash、CLI JSON 与 manifest 校验。
- 新增 `tools/test_xmnpu_frame_manifest.py`：13 项 host 测试，全部 PASS。
- 限制：只生成/校验 manifest，不执行 runner；输出期望值不包含设备输出 hash；
  大文件 hash 为流式但 seeded 仍按 8 字节块推进。
- Phase A.1 回归：`tools/test_xmnpu_runner_preflight.py` 14/14 PASS；两个模块 py_compile OK。

### 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python -m py_compile tools/xmnpu_frame_manifest.py tools/test_xmnpu_frame_manifest.py
tools/mlvenv/bin/python tools/test_xmnpu_frame_manifest.py
tools/mlvenv/bin/python tools/test_xmnpu_runner_preflight.py
```

## 9. Phase A.3 主机增量（2026-12-25）

- 新增 `tools/xmnpu_io_cache_plan.py`：host-only IO cache plan 与安全 tar 提取。
  - 提供 `cache_plan`（content dedup、size mismatch fail-closed）、`extract_output_tar`
    （strict missing member、corrupt/empty tar、unsafe member/destination fail-closed）、
    `sha256_file` 与历史别名 `_cache_plan`/`_extract_output_tar`/`_sha256_file`。
  - 不修改 `xmnpu_fsr402_full.py` 默认行为；未接 adb/设备，无设备访问。
- 新增 `tools/test_xmnpu_io_cache_plan.py`：17 项 host 测试，全部 PASS。
- 限制：未将原 FSR4 脚本改为 import 新模块（避免默认行为变化）；CLI 仅提供
  cache-plan JSON；tar 提取仍要求调用方提供输出条目与目标路径。
- A.1/A.2 回归：runner_preflight 14/14、frame_manifest 13/13、io_cache_plan 17/17 PASS；
  所有新增模块 py_compile OK。

### 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python -m py_compile tools/xmnpu_io_cache_plan.py tools/test_xmnpu_io_cache_plan.py
tools/mlvenv/bin/python tools/test_xmnpu_io_cache_plan.py
```

## 10. Phase A.4 主机 runner 生命周期 mock（2026-12-25）

- 新增 `tools/test_xmnpu_kgraph_runner_lifecycle.py`（host-only，4 项）：
  - `--frames=2` + R2P markers + 末尾 `R2P end frames_ok=2 requested=2 rc=0`；
  - teardown 通过 mock stats 断言 g_create/g_add/g_inst/g_launch/g_destroy/exec_destroy
    与 mem/mod 计数平衡；
  - handle-budget 拒绝：`--reuse-fd-budget 1`，rc=12，`budget_refused`，无输出、
    instantiate/launch 为 0、graph destroy 1；
  - instantiate 失败：rc=7，frame0 输出存在、frame1 未生成，stats 无 exec leak；
  - launch 失败：rc=8，frame0 输出存在、frame1 未生成，stats 全部 graph/exec 销毁。
- 复用 `test_xmnpu_kgraph_runner_cli.py` 的 mock lib/runner 构建与 seeded 输入；
  不调用设备二进制/adb/NPU，不改 runner guard 阈值。
- 回归：lifecycle 4/4 PASS；既有 runner_cli 19/19 PASS；A.1-A.3 仍 14+13+17 PASS；
  py_compile OK。

### 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python -m py_compile tools/test_xmnpu_kgraph_runner_lifecycle.py
tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_lifecycle.py
tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py
```
