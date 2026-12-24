# xmnpu P2 loop8 E0 语义补齐 SDK 同步（2026-12-24 09:42）

> 触发：P2 loop8 语义补齐研究（`tree-68568ca40b3dca2a` / `e0-decode`，kc-asm）交付
> `notes/xmnpu-p2-loop8-e0.md`：逐条复核 d44/d4c/d02/d00 的既有真机证据与缺口，
> 结论为 loop8 与任何 TMA 运行时计数循环继续冻结（未登记/未上机）；最小后续为
> 纯 VMEM E1 探针（另行 tree-e567ae9465fb4ded，未在本批）。本批仅同步文档到
> `sdk/xmnpu/`；无 tools/guard/测试改动，无 ELF/plan/证据/二进制。
> `artifacts/`、ELF/plan/证据与 `models/` 不随 SDK 同步。

## copied 4（root/SDK 逐文件 SHA-256 一致，仅笔记）

- 新增 `notes/xmnpu-p2-loop8-e0.md`（34,308 B，sha256
  `d91a034d602318b8005b433378c8270215c3360ba9fc987f49e987f9fa588627`）：
  d44 必需但条件/副作用未解、d4c 谓词仅推断、d02/13 0/满/异常未证、copyKernel 为
  VMEM 先例不能外推 TMA、E1 契约草案。
- 更新 `notes/xmnpu-toolchain-status.md`（135,806 B，sha256
  `3bd38ce485927367902e4124842dcf9a07edaf22bddb6b4814437321b84f2f72`）：
  新增 §64 E0 记录，loop8 仍冻结。
- 更新 `notes/xmnpu-v1-acceptance.md`（64,211 B，sha256
  `e72aaad5b551b4a65687ec2c258e297aed321d6f30cd9ea068af207a061f8459`）：
  09:46 校准，加入 E0 条目与 §0 通用性行；引用 §20–§64。
- 更新 `notes/xmnpu-p2-loop8-analysis.md`（31,658 B，sha256
  `0d12e36ab97a8ed5638ae7520f104d1f877f4e74378573ba5cc110f3358151c8`）：
  头部补记 E0 链接与结论，loop8 继续 fail-closed。

## 状态与边界

- E0 结论：`d44/02` 对 TMA A 通路必需，但精确条件与副作用未解；`d4c/02` 谓词仅推断
  `s250!=0`，zero-trip/零值/异常未证；`d02/13` 的 0x6004/0xc004 的 0/满/异常/扣减
  行为未证；copyKernel（32 词 VMEM）有 len=0/1/8 真机证据，但 TMA 与 d02/13 的
  stock 语料交集为 0，不能外推。loop8 入口无 zero-trip/上界、guard strict 13 errors、
  未登记；S1g 仅证明保留 word8 d44 时 A_SETUP 后 count read 不破坏静态 A/C 通路。
- E1：纯 VMEM 计数/零迭代早退探针，count 限定 u64@slot4+word5=0 的 {0,1,2}；
  完整 canary 输出与逐档 SHA pin；另行离线候选→guard→单窗；当前无 E1 候选或设备操作。
- 本批未修改 guard/tools/测试/既有冻结 ELF/plan；未触设备；无真机窗口。

## 终版

- 验证（root 离线、无设备）：QA 26/26（36.8 s）、guard 204/204、preflight 65/65；
  SDK notes 与 root 逐文件一致（4 篇 copied + 同步记录）。
- 根仓库（不入 SDK）：根 `README.md` 更新与所有证据/二进制；SDK 同步记录为本文件。
- 终版计数：233 tools / 217 篇 notes（notes/ 220 文件），全 SDK 1,325 文件 /
  295,433,319 B。
