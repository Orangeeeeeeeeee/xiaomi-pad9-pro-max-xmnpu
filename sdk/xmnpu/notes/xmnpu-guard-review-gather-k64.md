# P1 Gather K>64 单窗 runner 独立复核与真机收尾（2026-12-24，kc-guard3 审查 / lead 收尾）

状态：**单窗真机 PASS（2026-12-24 12:22:12，attempts=1、无重试）**。
§0–§5 为 kc-guard3 独立只读复核记录（未改文件、未触 adb/设备、未 commit）；
§6 起为 lead 收尾补入的真机结果与边界。

## 0. 结论

PASS（主机/静态安全复核通过，无阻断项，准予单一 lead 授权单窗）。仅执行
`k70_f16_rank4_1x1x1_outer_inner1` 一个冻结 case；不运行额外设备动作、不重试。

## 1. 输入与 SHA-256

- runner：`tools/xmnpu_p1_gather_k64_device.py`，720 行，sha256
  `2d41bdad2ad1bff51b5f2363095dea786e71ce11a2f3a0b518bca7f2e3344994`。
- host 测试：`tools/test_xmnpu_p1_gather_k64_device.py`，376 行，sha256
  `4d0441a045c49858b89cb31492165f0b461900557b9fd08b906277c8992df1a4`。
- artifacts（`artifacts/xmnpu/p1_gather_k64/k70_f16_rank4_lastaxis/`，8 文件）：
  plan `8a4afa6f…`（4 节点/3 边）、expected 140 B `289cbc11…`、
  `elf30_gatherFloat.elf` 23,832 B `9f607f81…`、`demo_add_f16_copy.elf`
  2,600 B `0721c025…`；其余输入/meta 见产物 PINNED。
- plan：2 个 stock `gatherHalfTmaSt`（K=64、6）+ 2 个 DemoAdd copy2d；Y buffer
  4096 B，前 140 B 为 expected、尾 3956 B 必须为 0（subbuf offset 128/size 3968）。

## 2. 主机/静态验证

- host 测试 **25/25 PASS**（`Ran 25 tests in 0.952s OK`）：冻结 pins/重现、篡改、
  缺失/多余文件拒绝、真实 guard strict、4096 B 全比较（140 expected + 3956 零）、
  短/坏尾拒绝、`attempts=1`/无 retry、boot_id/root/uptime、失败 FROZEN、
  cleanup、已有 evidence 目录拒绝。
- `--check`：`GUARD ... PASS (strict=True errors=0 warnings=0 infos=0 waived=163)`；
  `GATHER K>64 CHECK: PASS`；不触 adb。
- 163 waiver 全为既有 baseline：32×`d54/02` ISA_CTRL_UNCONFIRMED、10×`d4c/06`
  ISA_CTRL_UNVERIFIED、121×`d60` ISA_SYNC_UNVERIFIED；两 ELF 均在
  `BASELINE_ELF_SHA256`（guard:1227/1334）；`--no-waiver` 仍 FAIL errors=163；
  `git status` 无 guard diff，无 k70/gather 专用 waiver。

## 3. 运行期安全审查

- 只运行一个冻结 plan：4 节点/3 边，无备选 plan/重试、无其他设备操作、无新 ELF。
- 远端脚本（runner:319-339）：`flock -x 0`、`timeout 30`、`../xmnpu_kgraph_run`、
  3 个 `--in-file`、Y 输出；`run_once:429-634` 固定 `attempts=1`（:526），失败写
  `FROZEN.json`（:624），cleanup 在 finally（:602-621）；`--run` 必须
  `--confirm-window`，且 adb 前先执行 host preflight。
- 两 ELF 为既有 stock `gatherHalfTmaSt`/`gatherFloatTmaSt`（含既有 d44/d54 回边、
  unconfirmed d54 PC 基址），按 baseline policy-only 接受，非本 runner 新增；
  K=70 split 组合此前无真机证据，属本单窗 device-only 风险。

## 4. 非阻断发现（本次不改文件）

1. 状态锁只包住 NPU 执行；health/mkdir/push/pull/cleanup 在锁外（与既有 runner
   约定一致）。窗口前置须确认无并发设备任务、设备独占。
2. FROZEN 仅当前 evidence 目录级，无“历史 FROZEN 即拒绝”的全局检查；无重试依赖
   操作者/lead 纪律与证据留痕。
3. `guard_summary_ok` 只断言 `errors=0 warnings=0 infos=0`，未硬断言 `waived=163`；
   plan/ELF 精确 pin 已冻结输入，后续可加强。
4. `../xmnpu_kgraph_run` 依赖远端已存在且已审阅版本；`--check` 为 host-only，
   不验证远端 runner/`.devlock`，上窗前需确认。
5. 无真机验证时 cleanup/root/runner 路径/health 尚未证明；建议单次、全程持锁、
   timeout 30、boot_id 动态检查、失败立即冻结且不换 timestamp 重试。

## 5. 窗口前置与限制

批准单一冻结 case（8 文件 SHA）；窗口前 `--check` 仍 PASS、远端 runner（既有
已审阅版本）与 `.devlock` 就位、确认设备由本窗口独占；只执行一次，PASS 后再
登记/发布，FAIL 即冻结。复核全程只读，未改文件、未触 adb/设备、未 commit。

## 6. lead 真机单窗与收尾（2026-12-24 12:22，lead）

- 窗口前 lead 复核：无历史 `evidence_gather_k64_*`/FROZEN；`--check` PASS
  （strict errors=0 waived=163）；`list_agents` 仅 lead running（无并发设备任务）；
  只读查询远端 `.devlock`/runner：远端 runner sha
  `ae37d85af7f25167094d3710db9df04b2908f7554603f44238d6fa18001cf50c`（171072 B，
  既有 v5safe 审阅版），设备 boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uid=0。
- 唯一窗口：
  `tools/mlvenv/bin/python tools/xmnpu_p1_gather_k64_device.py --run --confirm-window`
  于 12:22:12 执行（持锁 `.devlock`、`timeout 30`、3 个输入、只跑一次）。**PASS**：
  `attempts=1`、`retry=false`、`variant_switch=false`、adb_rc/runner_rc=0/0、
  runner 0.104 s；`out_Y.bin` 4096 B，前 140 B == expected sha `289cbc11…`、
  尾 3956 B 全零，full sha `1bfb668b…`（`out_sha256` 字段为前 140 B 前缀哈希）；
  health before/after ok、boot_id 未变、cleanup rc=0、无 FROZEN。
  证据目录：
  `artifacts/xmnpu/p1_gather_k64/evidence_gather_k64_20261224_122212/`。
- 边界：只证明此冻结 f16 rank4 K=70 case 在既有 stock ELF 上单窗逐位；不证明
  其他 K>64 shape/i8、运行时索引 Gather、Scatter、通用 GEMM、TMA 计数循环、
  loop8/AB2b blocker 或 Gate M2；K>65535/非末轴 rank>5 限制不变。
- 文档指针：`notes/xmnpu-gather-k64.md` §6、`notes/xmnpu-guard.md` §9.67、
  `notes/xmnpu-toolchain-status.md` §70、`notes/xmnpu-v1-acceptance.md` 12:35 更新、
  本轮 SDK 同步记录 `notes/xmnpu-p1-sdk-sync-20261224-gather-k64-device.md`。
