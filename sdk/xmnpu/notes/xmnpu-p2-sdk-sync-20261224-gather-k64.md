# xmnpu SDK 补同步：P1 Gather K>64 前端多段化（2026-12-24 11:55）

> 事实源：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 为交付快照。
> 本次为 xmnpu v1.0 Round 14 的 P1 Gather K>64 前端多段化补同步
> （`tree-5605ccce6dab8de6`，Team task-16，kc-lower 实现 + lead 独立复核）：
> `tools/xmnpu_onnx_min.py` 将常量一维索引 Gather K>64 拆为转置→每段≤64 的 stock
> gather→layout_channel_concat→逆转置；K≤64 路径不变。**纯离线/主机，无设备操作，
> 无新 ELF/plan/guard 规则/waiver，不改 guard/preflight 行为。**

## 1. tools（1 更新 + 1 新增，共 2 文件）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `tools/xmnpu_onnx_min.py` | 66498 | `d98d526a1581d937917e916d5dae1180271c20145020612d02afe467a225f428` | 新增 `Frontend._emit_gather_k64`；Gather 分支 K≤64 原路径，K>64 多段化（+63/-2） |
| `tools/test_xmnpu_onnx_gather_k64.py` | 8228 | `559c69118a68f835afb2c6305cb4a71657b223e2053d7689985811e7c57fe41b` | 新增 13 用例 + 1 诊断（主机 `OM→GC.compile_graph→GC.interpret` vs numpy） |

## 2. notes（3 更新 + 1 新增 + 本同步记录）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `notes/xmnpu-gather-k64.md` | 7638 | `141a8ca623ea2d5a829e05eff7b85049b1fb53d8e89ed6bc7293940bd021c7d3` | 新增P1 Gather K>64 实现/验证/限制 + lead 独立 guard 13/13 复核 |
| `notes/xmnpu-toolchain-status.md` | 147542 | `e25ebde1195efd9507084db04933ccbdf0118f985c7ce405affd76abcd273e88` | 新增 §69 |
| `notes/xmnpu-v1-acceptance.md` | 69576 | `c27d87b5cf1544e46d16758628b1d5be80852d9c2d526d0f1f2a60fa15e8db03` | 顶部 11:50 bullet、§3.2 Gather 行、§5 仅主机/未真机注记 |
| `notes/xmnpu-general-compiler-roadmap.md` | 12120 | `aa48890c69f512e4dbe5c7bf68da42ef091229a6597ddc5ddba7f524a509f339` | 差距/P1 任务注记（单 stock gather K≤64 约束不变） |
| `notes/xmnpu-p2-sdk-sync-20261224-gather-k64.md` | 见文件 | 本文件 | 新增：本次同步记录（不参与自哈希） |

## 3. 本轮事实（主机/离线）

- **实现**：`Frontend._emit_gather_k64`（`tools/xmnpu_onnx_min.py`）：物理 axis 非末轴且
  rank≤5 时 `layout_transpose` 到末轴；indices 每 64 一段发 stock `gather`（1≤K≤64）；
  `layout_channel_concat(n=1,h=1,w=outer,dst_c=K)` 拼回；必要时逆转置；负 index/NHWC
  语义与原 Gather 分派保持。K≤64 仍单节点，不展开。`xmnpu_layout_ops.py` 未改。
- **主机测试**：新增 `tools/test_xmnpu_onnx_gather_k64.py` **13/13 + 诊断 OK**；覆盖
  f16/i8、rank1/4、axis0..3、负 axis、outer/inner=1、K=65/70/130、K=64 回归、NHWC
  Conv→Gather C/H K=70；最大展开 213 节点。回归：既有 gather `--local-only` 12/12、
  layout_ops 30/30、onnx_conv 9/9、onnx_slice 8/8、lowering 99/99、noncnn 52/52、
  ir 34/34、guard 209/209、preflight 65/65、QA 26/26（34.7 s）。
- **lead 独立 guard 复核**：13 个生成 plan 以既有 `sdk/xmnpu` stock ELF 临时 ELF root
  （`demo_add_f16_copy.elf`、`demo_add_f32_copy.elf`、`demo_add_u8_copy.elf`、
  `elf30_gatherFloat.elf`、`conv_16x16_c16_oc16_3x3_f16.elf`）逐个执行
  `xmnpu_guard.py plan --summary --elf-root ...`：**13/13 strict PASS（errors=0）**，
  仅既有 stock plan baseline waivers（单例 waived=163）；无新 ELF/guard 规则/waiver。
- **边界（不得外推）**：单 stock gather 仍硬限 K≤64（`E_GATHER_THREADS`）；前端 K>64
  **未真机执行**、无新 device PASS；K>65535 不支持（concat TMA u16 `dst_c`）；
  非末轴 rank>5 不支持（layout_transpose rank≤5）；运行时索引 Gather/Scatter、
  通用 GEMM、TMA 计数循环、AB2b blocker、S1f 冻结、S1e NOT RUN 与 loop8 冻结均不变。
- **无设备操作**：本轮只执行主机测试/guard 静态检查；不调用 adb/su/NPU，不生成新 ELF。

## 4. SDK 计数与同步清单

- 同步前：**239 tools / 224 notes.md**（`sdk/xmnpu/notes/` 227 文件），全 SDK
  **1,338 文件 / 295,742,261 B**。
- 本次复制：2 tools（1 更新 + 1 新增）+ 4 notes（3 更新 + 1 新增）+ 本同步记录
  = 7 个文件写入 `sdk/xmnpu/tools/`、`sdk/xmnpu/notes/`；无 runner/ELF/guard 改动。
- 同步后：**240 tools / 226 notes.md**（`sdk/xmnpu/notes/` 229 文件），全 SDK
  **1,341 文件 / 295,774,080 B**（约 295.8 MB）。
- root 与 SDK 的 7 个 tools/notes 文件 SHA-256 一致；`__pycache__`、ELF/plan、
  `artifacts/`、`models/` 与报告未入 SDK。
- 同步收尾：`sdk/README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与
  根 `README.md` 更新计数/时间线和本次记录指针；不改工具代码（`xmnpu_onnx_min.py`
  本轮已更新并在上表列出）。

## 5. 相关文档

- `notes/xmnpu-gather-k64.md`（实现/验证/限制）；`notes/xmnpu-toolchain-status.md` §69；
  `notes/xmnpu-v1-acceptance.md` §0 顶部/§3.2/§5；`notes/xmnpu-general-compiler-roadmap.md`
  差距与 P1 任务；本同步记录。
