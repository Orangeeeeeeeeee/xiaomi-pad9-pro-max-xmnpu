# Round 40 P4 CI 自包含 17 项与 ops 测试修复补同步

> 2026-12-25 06:30（Asia/Shanghai）· lead · 仅 CI YAML/测试/文档同步；未触设备/ADB、无新 ELF/plan。

## 1. 范围与结论

Round 40 将 `.github/workflows/xmnpu-local-ci.yml` 的 self-contained 主机回归从 10 项扩到 17 项，并修复
`tools/test_xmnpu_ops_kernels.py` 中 Round 34 后过期的 `mode="prod"` 拒绝用例；本轮只同步 **1 个测试
+ 5 篇 notes**（含本记录）。编译器/lowering/passes/内核/guard/preflight 均未改。workflow 只在根仓库，
不进入 SDK。

## 2. 同步文件（相对仓库根）

| 根文件 | 字节 | SHA-256 |
|---|---:|---|
| `tools/test_xmnpu_ops_kernels.py` | 27272 | `e8cc8f7e6481d3adbd75dee1144c2cee17ce11017700e2238c85ef32351abda4` |
| `notes/xmnpu-p4-ci-expand.md` | 5610 | `1302932037d64bf15804924ae1d9a2ae8f9b0d404274193af004f68b8f884757` |
| `notes/xmnpu-p4-ci-passes-selfcontained.md` | 5107 | `c807cb44269b84a7c5a0e959c093c48c56376dd6af79d33a4be3f0113a629120` |
| `notes/xmnpu-toolchain-status.md` | 220311 | `889dba0d5286c125d53ea9b730d0daaecfaa74a828cb60a08d2742c175ea6630` |
| `notes/xmnpu-v1-acceptance.md` | 95709 | `2203989f8398ccfd3bf02db7413580278fbafd4f98a83f51b443bc659def83ce` |
| `notes/xmnpu-p4-sdk-sync-20261225-ci-expand.md` | 本文件 | 同步后核对 |

目标位置为 `sdk/xmnpu/tools/` 与 `sdk/xmnpu/notes/` 下同相对路径。

## 3. 文档与计数

- 更新 `sdk/xmnpu/README.md` 标题与 Round 40 最新小节、`sdk/xmnpu/CHANGELOG.md` 顶部 Round 40 条目、
  `sdk/README.md` 顶部 Round 40 段落；根 `README.md` line 25 增加 Round 40 状态、line 40 增加本次 SDK 同步计数。
- 同步后统计：**247 tools / 282 notes.md**（notes/ 285 文件），sdk/xmnpu **1,406 文件 / 296792827 B**
  （文件字节求和，与历史口径一致；占位符 `000000000` 等长替换）。
- root 与 SDK 的共享文件 SHA-256 一致；本轮不改 runner 源码。

## 4. 验证

- 本机干净归档：`/tmp/round40_clean_ci.log`，17/17 自包含命令 rc=0（无 artifacts/prepared/golden；
  PyYAML `YAML_OK jobs=host-local,device-smoke`）；free-beam 独立复核 PASS：
  `/tmp/free_eval/beam_r40/review.md` 与 `/tmp/free_eval/beam_r40/logs/`。
- 主机回归：`/tmp/round40_regress.log` EXIT=0：IR 35/35、lowering **248/248**、passes 29/29、compile 32/32、
  guard 209/209、preflight 65/65、robustness 40/40、QA 26/26。
- 本轮未真机；未改 P2/P3 冻结项；未使用 iceman（按用户口径）。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_ops_kernels.py
# 17 项 self-contained 按 .github/workflows/xmnpu-local-ci.yml 中该步骤逐条执行
# 同步校验：对 §2 文件逐个 sha256sum 比较根仓库与 sdk/xmnpu 同名文件
```

## 6. 遗留

- GitHub Actions 远端未触发；device-smoke 未运行；后续模型库/e2e/QA 条件步骤仍依赖未入库资产；
  `test_reduce` 未直接数值覆盖 `prod`（低优先级）。
