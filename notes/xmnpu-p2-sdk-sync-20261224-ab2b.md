# xmnpu P2 AB2b B box8 blocker 文档同步（2026-12-24 09:10）

> 触发：P2 AB2b（3 描述符 B box8、M=1,K=8,N=512 f32）离线调查按 fail-closed
> 判定 **blocker**（无 3 描述符 B box8 实例、f00/f10 CFG 未解码；未生成候选
> ELF/plan/工具/测试，未登记 guard、未开真机窗口）。本轮仅同步笔记与文档到
> `sdk/xmnpu/`。`artifacts/`、ELF/plan/证据、二进制与 `models/` 不随 SDK 同步。

## copied 4（root/SDK 逐文件 SHA-256 一致，仅笔记）

- 新增 `notes/xmnpu-p2-gemm-ab2b.md`（13,888 B，sha256
  `ebf0bcf030ef8cbb47314d0d38eef053fb85c22e9347f06093ea13f4bb40678d`）：
  证据链（195 个 `.xkg/.plan`、1,900,273 个 3-TMA node 全 box rows=1）、限制与解除条件。
- 更新 `notes/xmnpu-toolchain-status.md`（133,051 B，sha256
  `e9f94db345f9cfec195785f749a2d0ff4566956e2a6ee7a4f760fedb4bba21f5`）：
  新增 §63 AB2b 离线 blocker 记录。
- 更新 `notes/xmnpu-v1-acceptance.md`（63,416 B，sha256
  `b1f49820ccdf10bcb543bc7ad77262e38779c9377a755e1fe8ecb9ce6da2b27b`）：
  09:10 口径校准，增加 AB2b blocker 条目与 §0 通用性行。
- 更新 `notes/xmnpu-p2-gemm-next.md`（27,940 B，sha256
  `66a800bf9ef74cc3a87c2b8d3eb90fb558a2df93b4128da86f9c355d08640032`）：
  顶部进展补记 AB2b blocker 与解除条件。

## 状态与边界

- 无 tools / guard / 测试文件改动；无 AB2b 候选、无 AB2b SHA 登记、无设备窗口。
- AB2b 结论：仓库内无 3 描述符 B box8 实例；f00/f10 17–18 bit CFG 未完整解码，
  DemoAdd/AB2a 的 A/B/C box1 值与 stock A/C 8 行值不足以推出 B box8 setup；
  setup 块不对称（DemoAdd A 22 词、B 15 词），目标 16 KiB B 窗口/基址亦无设备证据。
- 解除需解码 f00/f10/CFG 字段，或提供权威可审计的 3 描述符 B box8 参考 ELF/plan；
  之后另立任务先做无 ALU 搬运控制，再做 K=8 累加；C_SETUP 8 行/M=8 保持独立。

## 终版

- 根仓库（不入 SDK）：根 `README.md` 更新与所有证据/二进制；SDK 同步记录为本文件。
- 终版计数：233 tools / 215 篇 notes（notes/ 218 文件），全 SDK 1,323 文件 /
  295,389,015 B（约 295.4 MB）。
