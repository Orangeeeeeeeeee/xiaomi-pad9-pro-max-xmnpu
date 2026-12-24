# xmnpu SDK 补同步：P1 ReduceMean 唯一真机单窗（2026-12-24 15:20）

> 事实源：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 为交付快照。
> 本轮为 P1 ReduceMean 空间 axes 主机 lowering 后的 **唯一真机单窗** 收尾补同步：
> 冻结 f16 `ReduceMean(x[1,3,6,6] f32, axes=[2,3], keepdims=1)→y[1,3,1,1]` case
> 经新 runner 单窗 PASS；未新增 ELF、未改 guard/preflight 规则或 waiver
> （waived=88 均既有 stock baseline）。

## 1. tools（2：新增）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `tools/xmnpu_p1_reduce_device.py` | 42046 | `dee2e86d39eaca74ee458925bb4e01ffda720b3eca8fe5fbd9b5fb3398a16ae9` | ReduceMean 单窗 runner：10 个 PINNED、guard strict + preflight 前置、单 attempt/无重试、flock+timeout30、动态 boot_id/root/uptime 健康、输入 5248B/输出 4096B 拉取、仅前 32B 逻辑输出比较、失败 FROZEN、远端清理 |
| `tools/test_xmnpu_p1_reduce_device.py` | 28255 | `0ed4cb48036c99c7a244472a23b53cd0f19be31c3d0d27ea8250542334da34e3` | host-only 35/35：pins/guard/preflight、冻结/无重试、cleanup/health/过渡、CLI 拒绝；mock/FakeADB，无真实 adb |

## 2. notes（3 更新 + 1 新增 + 本同步记录）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `notes/xmnpu-p1-reduce-device.md` | 6693 | `df6af681adf067a87d899263dc35ff8f60dc934126c7f7d069b329d8bb80543e` | 新增：case/产物/guard/独立复核 7 Low-Nit/唯一窗口结果/边界/复现 |
| `notes/xmnpu-p1-reduce.md` | 5561 | `83e07aac3bbd752b975d1cb5e9f2df61620091e7c9599bb6ac7274033678a3a5` | 头部状态指向单窗设备证据；主机范围/拒绝边界不变 |
| `notes/xmnpu-toolchain-status.md` | 159513 | `e5b71cab5b92e45fd636e4444ba41e08681925e909ee51724c0fe47e05352db0` | 追加 §74：ReduceMean 单窗 PASS、guard waived=88、host 35/35、7 Low/Nit、边界 |
| `notes/xmnpu-v1-acceptance.md` | 75095 | `7f4c8ac84884cb4d23f57ce341db1b1a09b6a5e4cefae9c9d33091ef1282d78e` | 15:20 校准：ReduceMean 设备单窗、15:18 回归、§0 与引用 §74 |
| `notes/xmnpu-p1-sdk-sync-20261224-reduce-device.md` | 本文件 | 见文件 | 本轮同步记录（不参与自哈希） |

## 3. 真机结果与边界

- 唯一窗口：`--run --confirm-window`，evidence
  `artifacts/xmnpu/p1_reduce_static/evidence_reduce_20261224_151450/`；
  attempts=1、retry=false、variant_switch=false；runner/adb rc=0，elapsed 0.118 s；
  runner 日志 instantiate 3.584 ms、launch 1.529 ms；plan 20 nodes/25 edges/29 bufs、7077 B。
- 输出：`out_v_y.bin` 4096 B，sha256
  `a3d178177c48ded9f5389c8692ea21045a9864531a56a7e008426b7e44a21879`；
  io 前 32 B 有效 payload → NCHW `(1,3,1,1)`，finite、`max_abs=1.0173767805099487e-5`、
  atol=rtol=0.02；health before/after root、boot_id `26dedf3e…` 不变、uptime
  559464.47→559464.96；cleanup ok、无 FROZEN/error。
- 前置：guard strict `PASS errors=0 warnings=0 infos=0 waived=88`
  （16×ISA_CTRL_UNVERIFIED + 72×ISA_SYNC_UNVERIFIED，均既有 stock baseline：dense_cvt /
  demo_add_copy / demo_add_add / asm_param）；preflight `targets=1 plans=1 elfs=4
  unwaived=0 waived=88 missing=0`；独立复核 kc-guard3 Team task-23 PASS（host 35/35、
  `--check` PASS、PINNED 10/10、独立 ORT 复核、FakeADB 边界）；7 项 Low/Nit 记录为已知
  风险，不改窗口前文件（cleanup 错误字段、meta 非 PINNED、无跨 timestamp 全局 FROZEN、
  flock 范围、uptime nan、art_dir 未传、ResourceWarning）。
- 回归（15:18）：reduce runner 35/35、lowering 114/114、IR 34/34、compile 28/28、
  guard 209/209、preflight 65/65、QA 26/26（35.4 s）。
- 边界：仅此一个冻结 ReduceMean case（空间 axes `[2,3]`、keepdims=1、N=1/C=3/H=W=6、
  f16）；不证明单轴 `{2}`/`{3}` keepdims=1、keepdims=0、noop、Sum/Max/Min 真机、
  任意 axes/多轴/全轴、ReduceProd、NHWC view、N>1/其它 shape、f32、性能、生成内核或
  Gate M2/M3；AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、
  E1 仅纯 VMEM count∈{0,1,2}、CT16 单 case 边界均不变。
- 无新 ELF、无新 guard 规则/waiver；`artifacts/`、plan、ELF、权重与 `__pycache__` 不入 SDK。

## 4. SDK 计数与同步清单

- 同步前：**245 tools / 235 notes.md**（`sdk/xmnpu/notes/` 238 文件），全 SDK
  **1,355 文件 / 296,019,137 B**。
- 本次复制：2 tools（新增）+ 3 notes（更新）+ 1 新笔记（`xmnpu-p1-reduce-device.md`）+
  本同步记录 = 6 个文件写入 `sdk/xmnpu/tools/` 与 `sdk/xmnpu/notes/`；
  无 runner/guard/preflight 源码或规则变更。
- 同步后：**247 tools / 237 notes.md**（`sdk/xmnpu/notes/` 240 文件），全 SDK
  **1,359 文件 / 296,110,686 B**。
- root 与 SDK 对应 tools/notes 文件 SHA-256 一致；`__pycache__`、ELF/plan、`artifacts/`、
  `models/` 与报告未入 SDK。
- 同步收尾：`sdk/README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与根
  `README.md` 更新计数/时间线与本次记录指针。

## 5. 相关文档

- `notes/xmnpu-p1-reduce-device.md`；`notes/xmnpu-p1-reduce.md`；
  `notes/xmnpu-reduce-review.md`；`notes/xmnpu-toolchain-status.md` §72/§74；
  `notes/xmnpu-v1-acceptance.md` 15:20；本同步记录。
