# xmnpu SDK 补同步：P1 ConvTranspose CT16 唯一真机单窗（2026-12-24 14:40）

> 事实源：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 为交付快照。
> 本轮为 P1 ConvTranspose stride1 主机 lowering 后的 **CT16 唯一真机单窗** 收尾补同步：
> 冻结 f16 3×3 stride1 pad1 C=OC=16 x[1,16,16,16]→y[1,16,16,16] case 经新 runner 单窗 PASS；
> 未新增 ELF、未改 guard/preflight 规则或 waiver（waived=42 均既有 stock baseline）。

## 1. tools（2：新增）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `tools/xmnpu_p1_convtranspose_device.py` | 39567 | `2dc6db6d5fe5f5143fb80ef0fd9bc5902e89f7e3177be5abac6a1cd2cb562abc` | CT16 单窗 runner：10 个 PINNED、guard strict + preflight 前置、唯一窗口/attempts=1/no-retry、锁/timeout30、动态 boot_id/root/uptime 健康、8192 B 全量 NCHW 比较、失败 FROZEN、远端清理 |
| `tools/test_xmnpu_p1_convtranspose_device.py` | 28132 | `e6ed5c770bf29a8819a7acc78f15b8e8bf20deb4e660b094994036c26b4fe277` | host-only 35/35：pins 重现、guard/preflight、冻结/无重试、cleanup/health/过渡、CLI 拒绝；全部 mock/FakeADB，无真实 adb |

## 2. notes（4：3 更新 + 1 新增 + 本同步记录）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `notes/xmnpu-convtranspose.md` | 7475 | `a8faf0eaab727e4f41f3fa1dd2e3d8a48560bdfeb0fbf0a054d68d26be654292` | 状态更新；§6 CT16 唯一真机单窗证据/边界/已知 Low 复核项 |
| `notes/xmnpu-toolchain-status.md` | 156670 | `641c1956fa0b79b3744313d790a49bbd813d16ec2e391382e6cbf0592eb9bc63` | 追加 §73 CT16 单窗、回归 14:37 与边界 |
| `notes/xmnpu-v1-acceptance.md` | 73976 | `2b50ca8042b75a7dc18951a6bc52f057e5cbda86ad8918a4ced0bdd173d10588` | 14:38 校准：P1 CT 行、CT16 回归、§0 当前表与引用 §73 |
| `notes/xmnpu-guard-review-convtranspose-ct16.md` | 11808 | `c90df44bcc88ea4b389b7d066eb60afa8bd73261a53b5b32a22c4c963b823348` | 独立复核 kc-guard3（Team task-22）：PASS，6 项 Low/Nit 已知 |
| `notes/xmnpu-p1-sdk-sync-20261224-convtranspose-device.md` | 见文件 | 本文件 | 本轮同步记录（不参与自哈希） |

## 3. 真机结果与边界

- 唯一窗口：evidence `artifacts/xmnpu/p1_convtranspose_static/evidence_ct16_20261224_143457/`；
  attempts=1、retry=false、variant_switch=false；runner/adb rc=0，elapsed 0.129 s，graph 2 nodes、
  launch 1.058 ms；out 8192 B sha256 `31a475ae…`，全量 NHWC→NCHW f16→f32 比较
  max_abs=0.0036273003、atol/rtol=0.02、finite、shape [1,16,16,16] 正确；
  health before/after root、boot_id `26dedf3e…` 不变、uptime 单调；cleanup ok、无 FROZEN。
- 前置：`--check` guard strict PASS errors=0 warnings=0 infos=0 waived=42（9 CTRL_UNCONFIRMED +
  3 CTRL_UNVERIFIED + 30 SYNC_UNVERIFIED，均既有 stock baseline）；preflight targets=1/plans=1/
  elfs=2、unwaived=0 waived=42；独立复核 PASS（报告 sha `c90df44b…`）；6 项 Low/Nit 不改代码，
  作为已知风险记录（cleanup 失败时 result.error、meta 无 pin、跨 timestamp 无全局冻结检查、
  host 侧设备操作在 flock 外、uptime nan/inf、File 未关闭）。
- 回归（14:37）：CT 22/22、lowering 114/114、IR 34/34、compile 28/28、CT runner 35/35、
  guard 209/209、preflight 65/65、CT16 --check PASS、QA 26/26（34.8 s）。
- 边界：仅此一个冻结 f16 case 端到端 PASS；不证明 stride>1、output_padding>0、rank≠4、N>1、
  动态权重/偏置、其它 shape/dtype、性能、生成内核或 Gate M2/M3；不改变 AB2b B box8 blocker、
  loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 仅纯 VMEM count∈{0,1,2} 等既有边界。
- 无新 ELF、无新 plan 入 SDK、无 guard/preflight 规则变更；`artifacts/`、大权重、`__pycache__` 不入 SDK。

## 4. SDK 计数与同步清单

- 同步前：**243 tools / 233 notes.md**（`sdk/xmnpu/notes/` 236 文件），全 SDK
  **1,351 文件 / 295,923,869 B**。
- 本次复制：2 tools（新增）+ 3 notes（更新）+ 1 新复核笔记 + 本同步记录 = 7 个文件写入
  `sdk/xmnpu/tools/` 与 `sdk/xmnpu/notes/`；无 runner/guard/preflight 源码或规则变更。
- 同步后：**245 tools / 235 notes.md**（`sdk/xmnpu/notes/` 238 文件），全 SDK
  **1,355 文件 / 296,019,137 B**。
- root 与 SDK 的对应 tools/notes 文件 SHA-256 一致；`__pycache__`、ELF/plan、`artifacts/`、
  `models/` 与报告未入 SDK。
- 同步收尾：`sdk/README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与根
  `README.md` 更新计数/时间线与本次记录指针。

## 5. 相关文档

- `notes/xmnpu-convtranspose.md` §6；`notes/xmnpu-guard-review-convtranspose-ct16.md`；
  `notes/xmnpu-toolchain-status.md` §73；`notes/xmnpu-v1-acceptance.md` 14:38；本同步记录。
