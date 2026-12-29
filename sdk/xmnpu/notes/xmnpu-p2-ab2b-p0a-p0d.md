# P2-AB2b-P0A（V1/V3/V2）与 P0D-B8 离线实现笔记

**状态：均未上机，待 lead 批准单窗与安全评审。** 本轮仅主机离线（未触设备、未 adb/su、
未 push、未执行 `--run`）。基线 692eab2；设计依据 `notes/xmnpu-p2-ab2b-p0-design-pack.md`
（含 Q90 后修订）、Q88/Q89/Q90 解码笔记；Q93 后新增 commit 修正 P0-A plan（不复用 B8 plan）。

## P0-A：B8 单变量 f00/f10 差分（V1/V3/V2）

复用 B8 192 词 ELF 的 kernel/几何/窗口/输入/expected；每个变体只改一个 64-bit
word。**不复用 B8 plan**：Q93 指出 B8 plan node 绑定 ELF 文件名/kernel/marker
`P2-AB2b-B8`；新 ELF SHA→新文件名→plan 必新。三个变体各自生成新 plan（新 ELF
文件名 + 新 marker + 新合同，Q93 后 plan SHA 必新）；旧 B8 plan `97540bcb…`
（1143 B）保持原样、不被 P0-A 引用。

| 变体 | 变更位置 | 旧 word | 新 word | 新 ELF 文件名 | 新 ELF SHA256 |
|---|---|---|---|---|---|
| V1 | B f00 word[49] | `0xF000000000000010` | `0xF00000000001B010` | `probe_ProbeAb2bB8M8K8N512F32_71789d7c80.elf` | `71789d7c80abd8c792375f9365d161472fd8b300e9703fd032def86fd7108f4e` |
| V3 | A f00 word[34] | `0xF00000000001B010` | `0xF000000000000010` | `probe_ProbeAb2bB8M8K8N512F32_1e813f8274.elf` | `1e813f8274ffdd5315de0597b2445cab089e6073e0aa20e3114db4542de39592` |
| V2 | C f10 word[154] | `0xF100000000001006` | `0xF10000000000100C` | `probe_ProbeAb2bB8M8K8N512F32_5a6cbdfc8e.elf` | `5a6cbdfc8e168309505d26bc37665c640a6367c3e2c734a6afd6d1431b8afcb4` |

- ELF 均 3168 B（新内容/新 SHA/新文件名 token；kernel `ProbeAb2bB8M8K8N512F32` 不变）。
- 新 plan 均为 block=512、K=8；名 `tma_ab2b_p0a_v{1,3,2}_m8k8n512.xkg`，
  marker `P2-AB2b-P0A-V{1,3,2}`：
  - V1 1032 B，SHA256 `20c0c45d74cf8f8f8ffe6fb31579076db6ef3f5f109f5d7e17c5de7ab4024bdd`；
  - V3 1032 B，SHA256 `13ca7a42b396e6ac1f7cc0f5b13ce38a1ca594bb2b7dc52285dac7b5b7337e26`；
  - V2 1090 B，SHA256 `141f160943dad4caf6cf735f2799fab1ce94e5cdf8cc9cabc6d0a079db5d2c20`，
    plan 注释标 `V2 DEFERRED / NOT SCHEDULABLE`。
- V2 **延后、不可排窗**（Q93）：C f10 bits3:1 3→6（C_SETUP 模式 3→6，Q88 推断）
  可能按 24-word C_SETUP 读越界/无效描述符/hang；V2 仅保留离线实现/测试，
  guard `AB2B_P0A_DEFERRED=("V2",)`、generator `--list` 与 runner 均标 DEFERRED；
  runner `--dry-run/--run` 直接 REFUSED（rc=4，连 mock 窗口也不放行），需单独安全评审。
- 其余不变：input 32768 B `b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0`；
  expected 2048 B `0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2`；
  几何/窗口 A `[0x0000,0x0800)`、C `[0x4000,0x4800)`、B `[0x8000,0xC000)`；
  A box1/B box8/C box1，tensor 均 8；dispatch=1、block=512、shared=0x20000。
- oracle/比较：H1 同 B8；row0 2048 B 逐字节 + full 16 KB 的 NaN/Inf/zero-row/
  长度诊断；V2 预期不一定等于 B8 expected（模式切换待验证），expected 仍按
  B8 声明、不伪造。
- 新合同：`tma_probe_ab2b_p0a_v{1,3,2}_f32` / `..._plan`；guard 新增 8 个
  不可豁免码 `PLAN_AB2B_P0A_{SHA,ELF_SHA,ARGS,TMA,U32,BUFFER,LAUNCH,LAYOUT}`；
  waived=18/变体，`--no-waiver` FAIL 18。P0A 新 plan 文件/ELF 文件名/marker/
  合同一致性由 guard SHA 钉死与单测断言（篡改 marker/ELF token/plan 均拒）。
- 生成物 SHA256（Q93 后）：V1 SHA256SUMS `b378033b…`、meta `966442e2…`；
  V3 SHA256SUMS `d9a28add…`、meta `2b1b6b6a…`；V2 SHA256SUMS `a7769aec…`、
  meta `137232e2…`（ELF/plan/input/expected 见上；目录 `ab2b_p0a_v{1,3,2}/`）。

## P0-D-safe：B box8（B 窗口 [0x8000,0xC000)）

- 在 W4b-lite 基线上做独立变体；**复用 W4b-lite K=2 ELF 字节（不重编译）**：
  `probe_ProbeAb2bW4bLiteD2K2N512F32_9bda4e7d3d.elf`，2696 B，
  SHA256 `9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40`。
  设计包 line 85 旧稿称需新 ELF（窗立即数 0x9000→0xC000），但 Q90 后修订
  line 115–116 改为 B box8 使 word[48] 窗基址保持 0x8000、窗口大小由 plan
  P3 box 推导；**窗尾非 ELF 立即数，ELF 可复用**，故按 line 115–116 实现并
  记录此取舍（P0-A 侧则按 Q93：plan 必须新、不得复用 B8 plan）。
  word[48] 仍 0x8000；body `movi_v(2,0x8000+0x800*k)` 不变。
- plan：`tma_ab2b_p0d_b8_d2k2n512.xkg`，1117 B，
  SHA256 `b1ac99dee0e07c891909b0a6a1599f97c54684dc89df971118714caeacec3d20`；
  相对 W4b-lite plan 仅 B TMA P3 box rows `2→8`（B P1/P2 仍 `512,8,1` /
  `512,8,1,1`；A/C P1/P2/P3 不变）及 marker/注释/plan 名头。
- 几何：A `[0x0000,0x0800)`、C `[0x4000,0x4800)`、B `[0x8000,0xC000)`；
  B box8 即 512×8×4=16384 B；dispatch=2、K=2、block=512、shared=0x20000；
  三窗两两不重叠；H1 最大消费 B 行 2，最大读尾 `0x9800 < 0xC000`。
- oracle：H1（acc 初值 1.0f、T=9、两步 f32 舍入、k=0/1、block d 偏移 d）与
  W4b-lite 完全一致；input 复用 W4b-lite（32768 B，
  `ed13298534e49ca7734f94bb4524255bf89ac5a9f4cebc79cdd3e341119fcb4f`）；
  expected 4096 B（`out[0:4096]` 两行），
  `a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba`；
  rows 2..7 未定义；H1 与 18 个偏离假设判别/结果矩阵沿用 W4b。
- 新合同：`tma_probe_ab2b_p0d_b8_f32_plan`（template 仍为
  `tma_probe_ab2b_w4b_lite_f32`，共享 ELF 的 reviewed P1 条目不变）；
  marker `P2-AB2b-P0D-B8`；guard 新增 8 个不可豁免码
  `PLAN_AB2B_P0D_B8_{SHA,ELF_SHA,ARGS,TMA,U32,BUFFER,LAUNCH,LAYOUT}`；
  waived=12（W4b 同 12 个 findings），`--no-waiver` FAIL 12。
  生成物 SHA256：SHA256SUMS `4f2abf7f…`、meta `7899e996…`（`ab2b_p0d_b8/`）。

## 工具、runner 与安全门

- 新增：`tools/xmnpu_p2_tma_probe_p0a.py`、`tools/xmnpu_p2_tma_probe_p0a_run.py`
  （P0B 同构，显式 `--variant V1|V3|V2`）、`tools/xmnpu_p2_tma_probe_p0d_b8.py`、
  `tools/xmnpu_p2_tma_probe_p0d_b8_run.py`。
- runner 沿用已验证单窗模式：flock `.devlock`、锁内 runner SHA pin
  `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`（179896 B）、
  boot_id 门、timeout 30、attempts=1、失败 FROZEN、干净清理、`--check/--dry-run/
  --run --confirm-window`；本轮未执行 `--run`。P0-D runner 一次一窗；P0A
  V1/V3 可 dry-run，V2 始终 REFUSED。
- 未改旧合同/旧 ELF/旧 waiver/验收/阈值/AGENTS/roadmap；仅追加 P0A/P0D 合同与 Q93 后的 P0A plan 绑定（旧条目逐字节不变）。

## 回归与验证（全主机）

- 新增测试：`test_xmnpu_p2_tma_probe_p0a.py` 33/33、`..._p0d_b8.py` 31/31。
- 旧套件：B8 17、AB2a 17、M8N 16、P0-B 38、W4b-lite 39、W4a 46、W2 18、
  W3 30，全过。
- guard：`test_xmnpu_guard.py` 214/214 PASS（缺 gitignored 夹具时临时只读
  file-level symlink 后清理；注意 `_get_artifact_index` 不跟随目录 symlink）；
  P0A 各变体 strict PASS waived=18 / `--no-waiver` FAIL errors=18；
  P0D strict PASS waived=12 / `--no-waiver` FAIL errors=12。
- `git diff --check` 通过。

## 风险、停机条件与建议执行顺序

- 风险：V1/V3 仅改 f00 高位域、窗口/访问地址不变，风险中等；V2 改 C f10
  setup 模式（3→6），可能仍按 3-desc 语义或解释不同，风险中高，**延后单独
  评审**；P0-D B box8 只扩展声明窗，实际 H1 读至 0x9800 < 0xC000，但超 H1
  行读取行为仍由单窗验证；窗口不重叠。
- 停机条件（任一触发即停、保留证据、不重试）：异常输出（NaN/Inf/全零/行
  mismatch/short）、runner timeout / rc≠0、锁/runner SHA/boot_id 门失败、
  health 前后异常、设备重启或 root 丢失、NPU 挂死迹象。
- 建议顺序：V1 → V3 → 评估 → V2（延后，仅离线）；P0-D-safe 仅离线。每个变体
  需独立 lead 批准单窗与安全评审后方可 `--run --confirm-window`，禁止批量并行。
