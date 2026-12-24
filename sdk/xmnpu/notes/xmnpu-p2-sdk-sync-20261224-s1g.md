# xmnpu P2 S1g 计数读隔离增量 SDK 同步（2026-12-24 08:56）

> 触发：S1g（`gemm_probe_static_s1g_f32`，static8 保留 word8 d44、在 A_SETUP 后插入
> count read 的 160 词静态探针）经 lead 唯一真机单窗 PASS（2026-12-24 08:49:03–08:49:04，
> evidence `artifacts/xmnpu/p2gemm_static/evidence_s1g_20261224_084903/`）；同步本轮仅笔记
> 变更到 `sdk/xmnpu/` 快照。S1g 无新工具与测试文件，guard 登记早于本批（§9.56），
> 未修改 guard 或任何可执行工具。`artifacts/`、证据、ELF/plan/二进制与 `models/` 不随 SDK 同步。

## copied 5（root/SDK 逐文件 SHA-256 一致；仅笔记）

- `notes/xmnpu-guard.md`（408,229 B，sha256 `b8a920edc3728568605f86573ed91e38c3293265001f9264ee7a32fbcae77aa7`，
  §9.56 补记 S1g 真机 PASS 与边界）
- `notes/xmnpu-p2-gemm-static.md`（118,055 B，sha256 `3e61ea512eb87de23d59329ac9ac94149531225f60de3652a4e96a8452f42fd2`，
  头部/§0/§16 状态、新增 §19 S1g 结果）
- `notes/xmnpu-p2-loop8-analysis.md`（31,082 B，sha256 `79a15afa3b3adaf484e97800fedf005f9e9c6f66510ee70203c0f4ac5e1ee9e1`，
  E2 标为已完成/S1g PASS，loop8 仍 fail-closed）
- `notes/xmnpu-toolchain-status.md`（130,896 B，sha256 `fba633f9ec47d1e7df4dafb7cac72838d8b18cc3b1fd0136d4b276e94b9c2bd5`，
  新增 §62）
- `notes/xmnpu-v1-acceptance.md`（62,704 B，sha256 `5a5893bacbf3ed2d3ebbe0b891a0281745f6bc657dda9cfb9cae59aa8d88cd31`，
  08:54 校准 P2 状态）

## 状态与验证

- S1g：static8 保留 word8 d44，在 word35 插入 `d02/13 0x6004` count read；160 词，
  4 参数 box 512×8，全 8 行 C 输入/期望 16,384 B；ELF 3,264 B sha `517223ed…`、
  plan sha `17513d04…`。guard §9.56 已登记，`--check --variant s1g` strict PASS waived=18；
  `--no-waiver` 仍 FAIL 18（历史登记，未改 guard）。
- 真机唯一单窗 2026-12-24 08:49:03–08:49:04 PASS：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_s1g_20261224_084903/`；attempts=1、retry=false、
  variant_switch=false；runner adb_rc=0/rc=0；plan nodes=1 args=4 dispatch=1 block=512
  shared=0x20000；instantiate 0.260 ms、launch/sync 1.462 ms；out 16,384 B 全 8 行逐字节
  == expected，out sha `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f`；
  health 前后 ok、boot_id `26dedf3e…` 未变、uid=0、cleanup rc=0；无 FROZEN。
- 回归（2026-12-24 08:50–08:55，root 离线）：QA 26/26（36.9 s）、guard 204/204、
  preflight 65/65、gemm static 1145/1145、gemm static device 74/74、AB2a 269/269。
- 结论/边界：保留 word8 d44 时 A_SETUP 后插 count read 不破坏 A/C 全 8 行静态通路；
  结合 S1f 与 S1c_b 可归因 S1c_b 失败为 word8 d44 缺失/替换而非 count-read 本身。
  未证明 A_SETUP 前 count read、非零 count、分支/回边、zero-trip 或 loop/TMA 循环体；
  loop8 仍 fail-closed，S1f 冻结表不变，S1e 仍 device NOT RUN。

## 终版

- 仅根仓库（不入 SDK）：根 `README.md` 本批更新与所有证据/二进制；SDK 同步记录为本文件。
- 终版计数：233 tools / 213 篇 notes（notes/ 216 文件），全 SDK 1,321 文件 / 295,366,214 B（约 295.4 MB）。
