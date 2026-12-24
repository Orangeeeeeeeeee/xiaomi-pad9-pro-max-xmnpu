# xmnpu P2 E1 + TMA 字段解码 SDK 同步（2026-12-24 10:39）

> 事实源：`/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 是本地快照。
> 本轮同步 E1 真机三档结果与 TMA `f00/f10` 字段离线复核的 notes（无新增 runner 二进制、
> 无 artifacts/ELF/plan 入库、无设备操作；设备仅使用已有的 lock/timeout 单窗流程）。

## 触发

- E1 纯 VMEM count∈{0,1,2}：`tree-e567ae9465fb4ded`，guard 登记 `counted_loop_v1`
  + 3 个 exact plan SHA/ELF 绑定（`tools/xmnpu_guard.py:7127-7143`），
  三次独立单窗 2026-12-24 10:31–10:32 真机 PASS；证据在根工作区
  `artifacts/xmnpu/p2e1_device/evidence_e1_count{0,1,2}_20261224_1031*/`
  （不随 SDK 同步）。
- TMA 字段复核：`tree-d4fae5e896a78092`，`kc-elem` 仅交付
  `notes/xmnpu-p2-tma-cfg-decode.md`；lead 复核 22 行 SHA 表 22/22、代码行与结论，
  校准旧“强相关”表述，维持 AB2b blocker（不生成 B box8 候选、不登记、不上机）。

## 复制（16 个路径 = 15 个根文件 + 本同步记录）

tools（6）：`xmnpu_guard.py`、`test_xmnpu_guard.py`、
`xmnpu_p2_e1_vmem_loop.py`、`test_xmnpu_p2_e1_vmem_loop.py`、
`xmnpu_p2_e1_vmem_loop_run.py`、`test_xmnpu_p2_e1_vmem_loop_run.py`。

notes（9）：`xmnpu-p2-tma-cfg-decode.md`、`xmnpu-p2-e1-vmem-loop.md`、
`xmnpu-guard-review-e1-vmem-loop.md`、`xmnpu-guard.md`、
`xmnpu-p2-gemm-ab2b.md`、`xmnpu-p2-gemm-next.md`、
`xmnpu-p2-gemm-static.md`、`xmnpu-toolchain-status.md`、
`xmnpu-v1-acceptance.md`。

| 路径（相对根/SDK） | 字节 | SHA-256 |
|---|---:|---|
| `tools/xmnpu_guard.py` | 636,602 | `e6b83cc4ed0072b3dfcc6af3a7babe034433aa3450bb33115a543b20a82ad47d` |
| `tools/test_xmnpu_guard.py` | 400,899 | `a9f88f8186d4665836fe4d04e9a439b0259c9644788ad3dfc6287b00f0b10fbe` |
| `tools/xmnpu_p2_e1_vmem_loop.py` | 35,451 | `2847fbb30a86032ada53144bec4fdedbf824b64d4789d046bd5df817c83de8cd` |
| `tools/test_xmnpu_p2_e1_vmem_loop.py` | 22,532 | `1cd3107100eb3587c3e402cbcf5e058b8770c3bf7bdff186910217bb5cab9124` |
| `tools/xmnpu_p2_e1_vmem_loop_run.py` | 21,768 | `697d0fc0898434e87d471402829ad2dbc43b966ef504284f24cb730241242e3f` |
| `tools/test_xmnpu_p2_e1_vmem_loop_run.py` | 12,779 | `fe5ce4081b4fcf271f6015aee7271e4ae13973395b14411cc27241b742ae343a` |
| `notes/xmnpu-p2-tma-cfg-decode.md` | 29,130 | `9aeead840b9ad440ccb9e879ac86edd90292ed9bb3b3f89df15258ccfb1d35d0` |
| `notes/xmnpu-p2-e1-vmem-loop.md` | 19,959 | `5d5036b2258b13915b67bf201b12609680a1e1613047263d235314bdd7af55d8` |
| `notes/xmnpu-guard-review-e1-vmem-loop.md` | 11,055 | `e8a89a594178c5dee14f3eb49056e4dfd29cc773162b4bff86c5e3c06bf9e3a6` |
| `notes/xmnpu-guard.md` | 411,292 | `639ac730675da1e94b4e12bea609956122a0cb753900e9e7abbeb2619d5ae6f5` |
| `notes/xmnpu-p2-gemm-ab2b.md` | 14,877 | `a87850e3c00a61798ceef0db43602fdd8f7fc8d1ce8e6e490aa058b941c05050` |
| `notes/xmnpu-p2-gemm-next.md` | 28,562 | `755b836d53bdd14ecebbd10fab6766bcc099dae01a165e489795078117516389` |
| `notes/xmnpu-p2-gemm-static.md` | 118,775 | `c6bd57aa45886eb187d819af085d9d67e2fc3121e362cf25e156199da5fe3cb7` |
| `notes/xmnpu-toolchain-status.md` | 140,021 | `48f0e579625a87dd512940bc87b80097eac3dbccafd9a15f48043a94b50035df` |
| `notes/xmnpu-v1-acceptance.md` | 65,920 | `01e65289d447096c7378858a9202c5d7c50d3bb57887b971a57a63231883aed7` |

- 另复制本同步记录到 `sdk/xmnpu/notes/`；更新 `sdk/README.md`、`sdk/xmnpu/README.md`、
  `sdk/xmnpu/CHANGELOG.md` 与根 `README.md` 的计数/最新同步段。
- `sdk/xmnpu/tools/` 之前 233 个顶层文件 + 4 个 E1 新工具 = 237；`notes/` 221 篇 md
  （224 个文件）；全 SDK **1,333 文件 / 295,620,085 B**，无 `__pycache__`、无符号链接。

## 验证与边界

- 本轮完整离线回归（根工作区，10:37 收集）：QA 26/26（35.9 s）、guard 209/209、
  preflight 65/65、E1 静态 271/271、E1 runner 17/17、gemm static 1145/1145、
  gemm static device 74/74、AB0 250/250 + device 66/66 + run 6/6、AB1a 454/454 +
  run 8/8、AB1b 342/342 + run 9/9、AB2a 269/269 + run 9/9、e2e registry 3/3；
  未重跑的 e2e 29/29、noncnn 52/0、noncnn device mock 13/13 沿用 08:31 口径。
- E1 边界：仅证明 pinned ELF 的 stock copyKernel 纯 VMEM count∈{0,1,2} 的
  早退/canary/完整 8B 输出与改名后加载；不外推 count>2、TMA/f00/f10/3 描述符 setup、
  loop8、TMA 计数循环或通用 GEMM/Gate M2。`loop8`/TMA 循环仍冻结，AB2b B box8
  仍 blocker；S1f 冻结表、S1e NOT RUN 不变。
- `artifacts/`、ELF/plan/evidence、runner 二进制与 `models/` 不随 SDK 同步。
