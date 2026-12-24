# P2 E1 pure-VMEM 候选独立审查与 guard 登记（2026-12-24，kc-guard3）

状态：**已登记；device RUN（lead 三档单窗 PASS，2026-12-24 10:31–10:32）**。
本文 §0–§8 是原离线审查记录（未触 adb/设备/runner/远端，未改 E1 生成器/
测试/笔记/artifacts）；后续真机结果见 §9。审查时未改 `notes/xmnpu-guard.md`，
lead 收尾时补 §9.66。

## 0. 结论

- E1 的 32 词 text 与 stock `copyKernel` 逐词相同；ELF 仅 module/kernel 等长改名
  （61 B 差异），没有新的 ISA、TMA 或控制形式。
- E1 唯一的控制结构是 stock `copyKernel` 已验证的 `d44/02` 早退 + `d02/13`
  count 读并计数 + `d4c/02` 回边；count 固定为 u64 inline slot4，仅允许
  count=0/1/2 的 3 个精确 plan。
- **不能只靠通用 plan 语法**：在登记前，通用 `plan` 对 count=9/out cap=4/截断/
  3 个错序 arg 会 PASS（见原 E1 笔记 §3）。本次按 lead 要求实施“exact 3 plan SHA
  白名单 + exact ELF 绑定”并在解析前用 E1 标记兜底；两类新错误均为 hard，
  加入 `NONWAIVABLE_CODES`，旧 waiver/基线集合未放宽。
- 登记后 strict：ELF `errors=0 warnings=0 infos=1`，template `errors=0`，3 个 plan
  `errors=0`；`--no-waiver` 同样 `errors=0`（完全没有新 waiver 被使用）。
- 回归：guard **209/209**、preflight **65/65**、E1 静态 **271/271**、E1 run
  **17/17（E1 RUN PRECHECK: PASS）**、E1 `--check` rc=0。
- 风险只在真机：count=0/1/2 的 runner 输出初始化/比较范围与改名后加载行为未在
  设备证明；建议 lead 另批单窗（见 §7），一旦异常冻结、不重试。

## 1. 输入与重算 SHA

| 文件 | 大小 | SHA256 |
|-|-:|-|
| `e1_vmem_loop.elf` | 1560 B | `4d94ea9aeda6c26c030de4683199ddc3aeff88346100c75a3105a6fa921feed1` |
| `e1_count0.plan` | 232 B | `43c4f2c74cb43d41886b72023be7850d038dc0678e80ba33b27217f5eb4be531` |
| `e1_count1.plan` | 232 B | `d2fd47cb5d61423e7f6fc2eda369bb46c97eb3ed90c1c5c0d79c93b0a2371793` |
| `e1_count2.plan` | 232 B | `062df55f34400bfe77ece604f12184b3bee27f72e10b7f5a647379da0ddd29f6` |
| `e1_count0.input.bin` / count1 / count2 | 8 B each | `55c53f5d490297900cefa825d0c8e8e9532ee8a118abe7d8570762cd38be9818` |
| `e1_count0.expected.bin` | 8 B | `e0b5711a5b1bed6b8669816f9b4d9e2a92805ef2ec987fc98e6dcf9b93de1b5e` |
| `e1_count1.expected.bin` | 8 B | `f47c4f46949a1cedf6babeec56b68ab7a87886af399d03ffe7ae7b6a51b77cb4` |
| `e1_count2.expected.bin` | 8 B | `b063082908d4a06797726fc3ae49ff56b6c4433cdda3175eb4f11cfa170a02d0` |
| `index.json` | 15138 B | `3716d3e6f0b780a378d71349c0164c75b9425930327bda1b24a7a3be89c9da90` |

artifacts 目录：`artifacts/xmnpu/p2e1/`。E1 kernel text SHA：
`902a0ee8ef76fb0e810482eb905eb1576f26062c3fb8b440f6d27c3b658f04b0`。

## 2. ELF 与语义复核

- 1560 B、1 kernel、32 words（text 256 B）；`e1VmemLoop`，module
  `p2e1_vmem_loop.mida`；ABI `100200002026000018000000`、INFO
  `000000000000000004040000`、ARG `000302030403`（slot 0/2/4），dsmem=0。
- 与 `artifacts/xmnpu/kernels/asm_copyKernel.elf` 对照：32 词逐词完全相同，
  仅 module/kernel 名字等长改名（61 B）；没有额外 kernel、TMA descriptor、
  a00/a20/f00/f10、新 d00 家族。
- 词表结构（与 stock copyKernel 一致）：
  - word 0..14：stock prologue；word 8 为 `d02/13 0x6004`（count 读）；
  - word 15：`d44/02` 早退（len=0 分支到 epilogue word 28）；
  - word 16..19：u8 stride/VMEM load/sync/store body；
  - word 20..27：stock loop tail（含 word 26 `d02/13 0xc004` 更新与 word 27
    `d4c/02` 回边）；
  - word 28..31：epilogue + EXIT + NOP padding。
- 语义契约：count = inline u64 slot4；`in` 8 B 固定 `01 23 45 67 89 ab cd ef`；
  `out` 8 B 由 runner 初始化为 `0x55` canary；只有 `out[0:count] = in[0:count]`。
  因此 count=0/1/2 分别期望 `5555…`、`0155…`、`0123 55…`，比较完整 8 B。
  这是 stock copyKernel 的既有语义；E1 没有扩展 count 上限或 TMA。

## 3. 登记内容（`tools/xmnpu_guard.py`）

- `TEMPLATE_ELF_CONTRACTS` 精确 SHA 映射（`:4567`）：
  `4d94ea9a…feed1 -> counted_loop_v1`。没有新增 `TEMPLATE_CONTRACTS`，复用
  既有 `counted_loop_v1` 检查器。
- E1 常量与 3 个精确 plan 白名单（`:7127-7143`）：
  - contract `counted_loop_v1`、kernel `e1VmemLoop`；
  - ELF SHA `4d94ea9a…`、text SHA `902a0ee8…`、words=32；
  - plan SHA 仅 `43c4f2c7…`(count0)、`d2fd47cb…`(count1)、`062df55f…`(count2)；
  - ABI/INFO/ARG 常量。
- plan 检查分两层（都是 hard，未依赖旧 waiver）：
  1. 解析前 marker 兜底（`:11210`）：文本出现 `xmnpu P2 E1`/`e1_vmem_loop`/
     `e1VmemLoop` 但 SHA 不在 3 个白名单 → `PLAN_E1_VMEM_SHA`；
  2. 节点解析后（`:11975`）：E1 ELF 被非白名单 plan 引用 →
     `PLAN_E1_VMEM_SHA`；白名单 plan 引用非 E1 ELF（同 basename 替换等）→
     `PLAN_E1_VMEM_ELF_SHA`。
- 新错误码加入 `NONWAIVABLE_CODES`（`:1723-1724`），即使未来给 plan SHA 加
  waiver 也不能掩盖白名单/绑定错误。
- **未**把 E1 加入 `REVIEWED_P1_ELF_SHA256`、`BASELINE_PLAN_SHA256` 或
  `DEVICE_FAILED_*`：E1 本身 strict 0 errors，不需要任何 waiver；旧冻结表未动。

## 4. 负例实测

本地临时脚本（`/tmp/kcrev_e1_neg.py`，不进入仓库）从 `e1_count0.plan` 生成
以下突变，`waiver=True, strict=True` 下全部 FAIL：

| 负例 | 结果（ERROR） |
|-|-|
| count=9 | `PLAN_E1_VMEM_SHA` ×2（marker + node，均未 waiver） |
| out cap=4 | `PLAN_E1_VMEM_SHA` ×2 |
| 100 B 截断 | `PLAN_E1_VMEM_SHA`（marker） |
| 3 个 arg 错序 | `PLAN_E1_VMEM_SHA` ×2 |
| 注入 TMA 指令 | `PLAN_E1_VMEM_SHA` + `PLAN_PARSE` |
| `arg=u32:0 arg=u32:0` | `PLAN_E1_VMEM_SHA` ×2 + `ABI_ARG_COUNT_EXTRA` + `ABI_PARAM_SIZE` |
| 删除 plan 注释行 | `PLAN_E1_VMEM_SHA` ×2 |
| 精确 E1 plan + 同 basename 改 1 个 ELF word | `PLAN_E1_VMEM_ELF_SHA` |

另在 guard 测试类中覆盖：32 个逐词 XOR1 全部被 `counted_loop_v1` 拒绝；ABI/
INFO/ARG、长度、kernel 名等突变拒绝；mutated ELF 自动查找得到
`TEMPLATE_SHA_UNKNOWN`，显式 `counted_loop_v1` 也拒绝（`TEMPLATE_SKELETON`/
`TEMPLATE_META`）；3 个正例与 mutated ELF 的 binding 均有断言。

## 5. 测试与回归

| 命令 | 结果 |
|-|-|
| `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` | **209/209 PASS**（新增 5 个 E1 用例） |
| `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` | **65/65 PASS** |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_e1_vmem_loop.py` | **271/271 PASS** |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_e1_vmem_loop_run.py` | **17/17 PASS**, `E1 RUN PRECHECK: PASS` |
| `tools/mlvenv/bin/python tools/xmnpu_p2_e1_vmem_loop.py --check` | rc=0，产物重现 |
| `xmnpu_guard.py elf e1_vmem_loop.elf --summary` / `--no-waiver` | PASS，errors=0，infos=1 |
| `xmnpu_guard.py template ... --contract counted_loop_v1 --kernel e1VmemLoop --template-policy` | PASS，errors=0 |
| `xmnpu_guard.py plan e1_count{0,1,2}.plan --elf-root ...` / `--no-waiver` | 3/3 PASS，errors=0 |

E1 新测试类 `TestE1VmemLoopPolicy`（`tools/test_xmnpu_guard.py:7636`）包含 5 个
用例：注册与模板状态、词/metadata 负例、plan 白名单负例、精确 plan+mutated ELF
绑定、新错误码不可 waiver。

## 6. 风险与不能外推的边界

1. **未真机验证**：count=0/1/2 的本候选仍是 offline；runner 是否把 `out` 初始化为
   0x55、输出文件是否完整 8 B，需真机窗口确认；比较必须保持 `out[0:8]` 全 8 B，
   不能改成只比写入前缀。
2. **count 上限仅 2**：E1 的 8 B 输出只在 count≤2 时保留 canary；count=8/4096、
   TMA、A/B descriptor、8 行 C 等都不属于本候选。3 个精确 plan SHA 是硬边界。
3. **stock 控制仍存在**：E1 的 `d44/02` 早退、`d02/13` count 读/更新、`d4c/02`
   回边来自 stock `copyKernel`；E1 不是“无控制流”探针。其合法性依据是 stock
   既有验证 + exact plan count 白名单；不能把此结论外推到其它 count 或 TMA 循环。
4. **改名未真机证明**：text 与 stock 逐词相同，但 module/kernel 改名后的 loader
   行为属于待设备验证假设；窗口需 pin ELF SHA。
5. **通用 plan 缺口仍在**：对非 E1 plan，既有通用 plan 语法能力不能当成 count
   上限证明；本次只对 E1 的 exact 3 plan 白名单做了 hard 约束，未改动其他
   legacy plan 政策。

## 7. 窗口前置建议（仅建议，未执行）

- 由 lead 另行批准后，使用单一窗口、一次一个 count；建议顺序 count=0 → 1 → 2。
  每档固定 ELF SHA、对应 plan SHA、input/expected SHA，禁止临时改 count。
- 运行前置：`xmnpu_guard.py elf e1_vmem_loop.elf --summary`、3 个 plan 的
  strict、`xmnpu_p2_e1_vmem_loop_run.py --check` 均 PASS；检查 boot_id、uptime、
  root、空闲设备锁；`timeout 30`、单次、失败即冻结、不重试、不切变体。
- 运行后检查完整 `out[0:8]` 与 expected 的 SHA；count=0 首先确认 runner 的 `out`
  初始化是 0x55；任何异常（包括健康/超时/输出多字节）停止并报告 lead。
- 未获 lead 批准前不触 Android/adb/设备；本审查没有执行任何设备命令。

## 8. 修改文件

- `tools/xmnpu_guard.py`（E1 常量、template SHA 映射、plan 白名单/ELF binding、
  `NONWAIVABLE_CODES`）
- `tools/test_xmnpu_guard.py`（新增 `TestE1VmemLoopPolicy`，5 用例）
- `notes/xmnpu-guard-review-e1-vmem-loop.md`（本文件，新增）

未修改：E1 生成器/测试/笔记/artifacts、旧 guard 冻结表、旧 waiver 表。

## 9. 真机单窗补记（2026-12-24 10:31–10:32，lead）

- lead 独立复核：`tools/xmnpu_guard.py` sha
  `e6b83cc4…`、`tools/test_xmnpu_guard.py` sha `a9f88f81…`、本文件 sha
  `ca36d3e0…` 与报告一致；template strict `errors=0 warnings=0 infos=1
  waived=0`，3 plan strict `errors=0`；`xmnpu_p2_e1_vmem_loop_run.py --check
  --count 0/1/2` 全 PASS；guard 209/209、preflight 65/65、E1 静态 271/271、
  runner 17/17。
- 真机三档（每档独立窗口、持锁、timeout 30、单次、完整 8B 比较）：
  count0（evidence `evidence_e1_count0_20261224_103138`，out sha
  `e0b5711a…` = `5555555555555555`）、count1
  （`evidence_e1_count1_20261224_103157`，out sha `f47c4f46…` =
  `0155555555555555`）、count2
  （`evidence_e1_count2_20261224_103206`，out sha `b0630829…` =
  `0123555555555555`）全部 `out == expected` 8B 逐字节；attempts=1、
  retry=false；adb_rc/rc=0/0；runner 0.103/0.119/0.106 s；health before/after
  ok、boot_id `26dedf3e…` 未变、cleanup ok、无 FROZEN。
- 结论：E1 在 pinned ELF/3 plan 下真机 PASS，只证明 stock copyKernel 改名后
  纯 VMEM count 0/1/2 早退/canary/完整输出语义；不外推到 TMA、f00/f10、
  loop8/计数循环、count>2、M/K GEMM 或 Gate M2。AB2b blocker 不变。
