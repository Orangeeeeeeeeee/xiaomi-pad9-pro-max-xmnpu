# xmnpu P2 E1：纯 VMEM 零迭代/计数拷贝离线探针候选（task-13）

状态：**OFFLINE_ONLY → guard 已登记 → 真机 count=0/1/2 三档单窗 PASS
（2026-12-24 10:31–10:32，lead）**。原离线候选只做静态/CPU 参考与 guard
precheck，未改 guard/既有 tools/notes/artifacts；后续登记与真机证据见 §8。
原 §4/§5 的“未登记/未上机”为历史记录。

产物：

- 生成器：`tools/xmnpu_p2_e1_vmem_loop.py`
- 测试：`tools/test_xmnpu_p2_e1_vmem_loop.py`
- 产物目录：`artifacts/xmnpu/p2e1/`（ELF / 3 个 plan / input / expected / meta / index）

## 1. 设计：为什么它是 stock copyKernel 骨架的最小零迭代探针

核心依据是已真机验证的 stock `copyKernel`（`asm_copyKernel.elf`，sha256
`b635c78773c08b631fa6a1c1c572f2570d23614eca54e38a3e73c6de6e9ec449`）：

- 语义 `out[i] = in[i], i < len`，单位为 **u8（1 element = 1 byte）**
  （`tools/xmnpu_kernels.py:54-60`，`notes/xmnpu-asm.md:187-189`）。
- 32 word，`sreg=16, vreg=2, dsmem=0`，ABI `100200002026000018000000`，
  INFO `000000000000000004040000`，ARG `000302030403`（slot 0/2/4，
  dtype=3 = 8 字节 inline）。
- 真机 stock 边界已验证：len=0 早退、输出 4096B 全 0x55；len=1/8 等通过
  （`notes/xmnpu-asm.md:203-215`）。这是 E1 的“count=0 安全”与边界 oracle。
- 候选 ELF 的 32 个 instruction word **逐词等于** stock
  `COPY_KERNEL_WORDS`（kernel text sha256
  `902a0ee8ef76fb0e810482eb905eb1576f26062c3fb8b440f6d27c3b658f04b0`），
  没有 TMA descriptor、a00/a20/f00/f10、C_SETUP、新 d00 家族或未解码指令。
- 唯一改动是等长改名以保持 1560B 大小并让 ELF 字节差异仅落在名字字符串：
  - module: `xmnpu_asm_copy.mida` (19B) → `p2e1_vmem_loop.mida` (19B)
  - kernel: `copyKernel` (10B) → `e1VmemLoop` (10B)
  - raw ELF 差异：**61 字节 / 8 段**（4 处 kernel name、1 处 module name 分成
    3 段），text/ABI/INFO/ARG/dsmem 完全相等。
- 没有 E1 新指令或 TMA：本候选只验证 VMEM count 边界（0/1/2）。它与 E0
  发现（`notes/xmnpu-p2-loop8-e0.md`、`notes/xmnpu-p2-loop-semantics.md`
  及 stock copyKernel 证据）一致：纯 VMEM 拷贝的 `d44/02` 早退 + 裸计数
  u64@slot4 有已证明的 stock 先例；TMA 循环仍未证明。

E1 语义契约：

```
count = u64 at inline arg slot 4 (arg=u64:N, N in {0,1,2})
in    = fixed 8 bytes 01 23 45 67 89 ab cd ef (loaded by --in-file)
out   = 8-byte buffer initialized by runner `buf out 8 out` -> 0x55 canary
expected out = [0x55]*8; out[:N] = in[:N]
compare = entire declared output buffer out[0:8], 8 bytes
```

输入固定为 8 字节、每档不同 count 输出不同，避免“全 0/全 0x55/恒等”混淆：

- N=0: `55 55 55 55 55 55 55 55`
- N=1: `01 55 55 55 55 55 55 55`
- N=2: `01 23 55 55 55 55 55 55`

这是 CPU reference 期望，不是 VMEM 仿真；未执行任何在机/仿真器验证。

## 2. 产物与 SHA256（本地确定性生成）

`tools/mlvenv/bin/python tools/xmnpu_p2_e1_vmem_loop.py --emit --check`

| 文件 | SHA256 |
|---|---|
| `e1_vmem_loop.elf` (1560B) | `4d94ea9aeda6c26c030de4683199ddc3aeff88346100c75a3105a6fa921feed1` |
| `e1_count0.plan` | `43c4f2c74cb43d41886b72023be7850d038dc0678e80ba33b27217f5eb4be531` |
| `e1_count1.plan` | `d2fd47cb5d61423e7f6fc2eda369bb46c97eb3ed90c1c5c0d79c93b0a2371793` |
| `e1_count2.plan` | `062df55f34400bfe77ece604f12184b3bee27f72e10b7f5a647379da0ddd29f6` |
| `e1_count0.input.bin` / `e1_count1.input.bin` / `e1_count2.input.bin` (8B) | `55c53f5d490297900cefa825d0c8e8e9532ee8a118abe7d8570762cd38be9818` |
| `e1_count0.expected.bin` (8B) | `e0b5711a5b1bed6b8669816f9b4d9e2a92805ef2ec987fc98e6dcf9b93de1b5e` |
| `e1_count1.expected.bin` (8B) | `f47c4f46949a1cedf6babeec56b68ab7a87886af399d03ffe7ae7b6a51b77cb4` |
| `e1_count2.expected.bin` (8B) | `b063082908d4a06797726fc3ae49ff56b6c4433cdda3175eb4f11cfa170a02d0` |
| `e1_count0.meta.json` | `bf36889eadfb46f4871ef9d6e034f5cda20dd6dbeb7f7b23b3b8fa229eaff461` |
| `e1_count1.meta.json` | `a502e9842ac64038294bde5416993645bbbc9cc96e509122d5744a529335f28c` |
| `e1_count2.meta.json` | `bf4ec43c5316c68976946850a88062bbee2d55001779ec0e5f2267ce3e39b4b6` |
| `index.json` | `3716d3e6f0b780a378d71349c0164c75b9425930327bda1b24a7a3be89c9da90` |

stock 编译器/基线复核：

- `asm_copyKernel.elf` = `b635c78773c08b631fa6a1c1c572f2570d23614eca54e38a3e73c6de6e9ec449`
- `elf07_copyKernel.elf` = `79fb48098b69033b63a2d97a15031b278fe3fe067b72b5195a82eae6c3fd29c3`
- 用 stock 名/模块经 `xmnpu_asm.copykernel_asm()` + `kernel_def` + `build_elf`
  重建，字节完全等于 stock ELF；`elf07` 的 kernel[8] 32 词与 metadata
  也相同。

### 2.1 候选 ELF 32 词表（与 stock copyKernel 逐词相同）

| idx | word (LE) | 角色 |
|---:|---|---|
| 0 | `0x70000f1000000008` | stock prologue prefix15 |
| 1 | `0x70201f0200000fff` | prefix15 |
| 2 | `0x6020013000001100` | prefix15 |
| 3 | `0x60200f310000000a` | prefix15 |
| 4 | `0x70201f0200000000` | prefix15 |
| 5 | `0x60208f2000001100` | prefix15 |
| 6 | `0xd2007f0100000000` | prefix15 |
| 7 | `0xd2006f0000000007` | prefix15 |
| 8 | `0xd02faf1300006004` | prefix15 |
| 9 | `0xd200af01ffffffff` | prefix15 |
| 10 | `0xd0006f290000700a` | prefix15 |
| 11 | `0xd000602000008006` | prefix15 |
| 12 | `0xd2008f00000000f7` | prefix15 |
| 13 | `0xd0006f2000006008` | prefix15 |
| 14 | `0xd20f7f0000000006` | prefix15 |
| 15 | `0xd44f7f020000000d` | stock `d44/02` 早退 → epilogue word 28 |
| 16 | `0xd2006f0100000001` | body `movi_s s6=1`（u8 stride） |
| 17 | `0x80000f3001000802` | VMEM load `in` → v0（b4=0x30 u8，s2） |
| 18 | `0xd600010100000000` | canonical sync |
| 19 | `0x82000f3001000800` | VMEM store v0 → `out`（b4=0x30 u8，s0） |
| 20 | `0xd200bf000000000a` | stock loop tail |
| 21 | `0xd0204f060000a004` | stock loop tail |
| 22 | `0xd0200f0600006000` | stock loop tail |
| 23 | `0xd0202f0600006002` | stock loop tail |
| 24 | `0xd200cf0000000007` | stock loop tail |
| 25 | `0xd200df0000000007` | stock loop tail |
| 26 | `0xd02faf130000c004` | stock loop tail（d02/13 0xc004） |
| 27 | `0xd4cfaf02000ffff6` | `d4c/02` 回边 → body word 17 |
| 28 | `0xd00f7f21000080f7` | epilogue `d00/21 0x80f7` |
| 29 | `0xd400000100000000` | EXIT |
| 30 | `0xd400000000000000` | NOP padding |
| 31 | `0xd400000000000000` | NOP padding |

## 3. plan 契约与负例

canonical plan（三档仅 `count` 数字和 `arg=u64:N` 不同）：

```
# xmnpu P2 E1 pure-VMEM zero-trip/counted-copy offline probe
# status: OFFLINE_ONLY_NOT_DEVICE_APPROVED; count=0; unit=u8; out=8B canary=0x55
buf out 8 out
buf in 8 zero
node n0 e1_vmem_loop.elf e1VmemLoop arg=ptr:out arg=ptr:in arg=u64:0
```

生成器自带的 `validate_plan_text` / `check_elf_bytes` 逐字节锁定：

- 只允许 count ∈ {0,1,2}（bool/float/str/负数/≥3 拒绝）；
- 只允许 `arg=u64:<count>` 在 slot4；`u32`/dummy/slot8/缺参/多参/错序拒绝；
- 只允许 `buf out 8 out` 与 `buf in 8 zero`；容量/初始化 token 错误拒绝；
- 截断（无末尾换行）、缺/多 node、额外 TMA 词或 directive、错 ELF/kernel 名拒绝；
- 32 个 text word 全等 stock；任一 word XOR 1、TMA a00 注入、截断 ELF、
  改 ABI/INFO/ARG/dsmem/module/kernel/额外 kernel 全部拒绝。

注意：**当前通用 guard 的 base plan 政策不是 E1 count/canary 白名单**。在
/tmp 复制候选 ELF 后的只读 probe 观测到：

| 负例 plan | 我们的 validator | 当前 `xmnpu_guard.py plan` 基线 |
|---|---|---|
| count=9 | 拒绝 | PASS（rc=0） |
| out cap=4 | 拒绝 | PASS（rc=0） |
| 截断（100B） | 拒绝 | PASS（rc=0） |
| 3 个错误顺序 arg（缺 `ptr:in`） | 拒绝 | PASS（rc=0） |
| 追加未知 `tma` directive | 拒绝 | FAIL `PLAN_PARSE`（rc=1） |
| `arg=u32:0 arg=u32:0`（4 args） | 拒绝 | FAIL `ABI_ARG_COUNT_EXTRA`/`ABI_PARAM_SIZE`（rc=1） |

因此 guard 登记必须带 exact plan-SHA 白名单/窗口包装层校验（见 §4），不能只靠
现有通用 `plan` 通过就推论 count 边界安全。

## 4. guard 登记信息（仅提案，guard 未改）

建议对 lead 的登记项：

- **Exact ELF SHA → template contract**：
  `TEMPLATE_ELF_CONTRACTS["4d94ea9aeda6c26c030de4683199ddc3aeff88346100c75a3105a6fa921feed1"] = "counted_loop_v1"`
  （或新 `p2_e1_vmem_loop_v1` 策略；本候选的 32 word 结构本身已被现有
  `counted_loop_v1` 检查器接受）。
- **Plan SHA256 白名单**（必须三个全列，不允许“格式匹配的任意 count”）：
  - count0: `43c4f2c74cb43d41886b72023be7850d038dc0678e80ba33b27217f5eb4be531`
  - count1: `d2fd47cb5d61423e7f6fc2eda369bb46c97eb3ed90c1c5c0d79c93b0a2371793`
  - count2: `062df55f34400bfe77ece604f12184b3bee27f72e10b7f5a647379da0ddd29f6`
- **契约字段**（与 `index.json` / meta 一致）：
  - ELF size=1560，1 kernel，32 words，16 个 hex word 与 stock 相等；
    kernel text sha `902a0ee8ef76fb0e810482eb905eb1576f26062c3fb8b440f6d27c3b658f04b0`；
  - module `p2e1_vmem_loop.mida`、kernel `e1VmemLoop`；
  - ABI `100200002026000018000000`、INFO `000000000000000004040000`、
    ARG `000302030403`、`dsmem=0`、control `0x2620`、mode `0x18`；
  - count = slot4 u64，仅 `{0,1,2}`；word5 high32=0；禁止 u32+dummy/slot8；
  - buffer：`out` 8B init `out`（runner 置 0x55 canary）、`in` 8B init `zero` +
    `--in-file` 固定 8B；compare = **整个 8B `out[0:8]`**；
  - TMA/descriptor/a00/a20/f00/f10/C_SETUP/新 d00 家族禁止；
  - 固定 input sha `55c53f5d49...`，expected shas 按上表；不可接受任意输入/只
    compare 写入前缀。
- **建议的 guard/包装层负例断言**：count ∉ {0,1,2}、u32+dummy、slot 错位、缺/
  多 arg、容量 ≠8、截断、TMA 注入、ELF 任一 word/metadata 改动、SHA 不匹配、
  错名字/额外 kernel 都必须拒绝。目前本地 `tools/test_xmnpu_p2_e1_vmem_loop.py`
  对本地 validator 已覆盖这些；guard 若要单独登记，需新增 exact-plan 白名单检验。
- 当前 precheck 实测（见 §6 命令）：`elf` strict PASS；`template --contract
  counted_loop_v1 --kernel e1VmemLoop` strict PASS；`plan --elf-root artifacts/xmnpu/p2e1`
  strict PASS（三档）；默认 `template` 自动查找因 SHA 未登记而
  `FAIL/TEMPLATE_SHA_UNKNOWN`（rc=1，error 1）。**登记前该 FAIL 是预期**，
  不能把默认 template PASS 当作已登记；登记后再复跑应变为 PASS。

### 4.1 建议的单次真机窗口（仅建议，本任务未执行）

建议由 lead 在批准后，用单个窗口、完整 SHA 校验和固定 expected 做 count=0/1/2
三档（每档仍应为单次 node、timeout；任何一档异常立即停，不重试）：

```bash
# 示意：lead 的设备脚本应把 artifacts/xmnpu/p2e1/ 下 3 个 plan、input、expected
# 与 e1_vmem_loop.elf 复制到独立远端目录，并 pin 下 ELF/plan/input/expected
# 的上述 SHA；runner 调用（每档单独 timeout 30 + 已有 .devlock，仅示意）：
timeout 30 /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run \
  --plan e1_count0.plan --elf-dir . \
  --in-file in:e1_count0.input.bin --out-file out:e1_count0.out.bin
```

（上例为 count=0；count=1/2 换对应 plan/input/out 名；`out` 声明 8B 且需确认
runner 用 `out` token 初始化为 0x55。远端镜像二进制 SHA 仍由 lead 按设备
实际值 pin；本任务没有 push、没有 adb、没有设备操作。）

## 5. 与 E0/stock 的关系与限制/风险

1. **离线未上机**：所有 expected 是 CPU 契约值；运行行为未验证。尤其
   “runner 的 `out` 初始化 = 0x55 且输出文件包含整个 8B buffer”需窗口首测
   用 compare 结果确认；若 runner 只写 used 区/初始化不同，expected 比较会
   暴露差异，不能静默放松 compare。
2. **等长改名不变性**：候选只改 module/kernel 名字，text/metadata 与 stock
   逐字节等价；但“改名后 ELF loader/guard name lookup 不改变行为”属于推断
   （形式上 kernel name 是字符串，不影响 32 word）。真机窗口需固定该 ELF
   SHA 才能证明。
3. **count 上限只到 2**：8B buffer 内 count=2 是保持 canary 的最大边界；
   count=8/4096 及 TMA 循环不在 E1，未生成也不应外部改 plan 使用。
4. **kernel 参数语义**：E0 语义链记录 stock 裸计数 u64@slot4 在 copyKernel
   中可用（`notes/xmnpu-p2-loop-semantics.md`/`notes/xmnpu-p2-loop8-e0.md`）；
   本候选未假设 TMA 循环的 d02/13 计数通路。
5. **guard 未改/未登记**：本任务只交付提案。若要正式执行，lead 需在 guard
   登记 exact SHA/plan 白名单或加窗口脚本层强校验，并重新跑严格 precheck。
6. **通用 guard plan 偏松**：如 §3，count9/cap4/截断/错序在现有 `plan` 基线
   仍 PASS；在未加白名单/包装校验前，不应仅凭 guard plan PASS 执行或接收
   产物。本地 `tools/test_xmnpu_p2_e1_vmem_loop.py` 已拒绝这些负例。
7. **词级负例覆盖**：本地测试逐个翻转 32 个 word 均被 `check_elf_bytes`
   拒绝；模板契约 `counted_loop_v1` 对篡改 word 报 `TEMPLATE_BODY`，对 ARG
   注入报 `TEMPLATE_META`，均在离线 precheck 中验证。

### 5.1 E1 通过/失败判定清单（真机窗口执行后，不含 TMA）

通过（全部严格满足，单窗 SHA 匹配后才成立）：

1. `e1_vmem_loop.elf` sha256 = `4d94ea9a…feed1`，三个 plan/input/expected 的
   sha 与上表逐一匹配，ABI/INFO/ARG/32 words 同 stock；没有 TMA/额外词。
2. 三个 count 档（每档一个 window）runner 结果（Launch/Stream/DeviceSync）
   均正常、无超时/崩溃；输出文件长度 >=8 且前 8 字节**全部**逐字节等于
   `e1_countN.expected.bin`：N=0 全 0x55；N=1 `01 55…`；N=2 `01 23 55…`。
3. out 初始值确为 0x55（count=0 整 8B 保持 0x55），证明全缓冲 canary 比较
   而非只比较已写区；count1/2 的未写尾字节仍为 0x55。
4. 输出写入不越出 8 字节（runner 输出长度/后续 canary 不变），输入文件不被
   改写（若 runner 可观测）。

不通过/停止（不得重试或放宽 compare）：

1. count=0 输出出现非 0x55（含全 0/输入内容）→ 早退/初始化/归属假设不成立；
   立刻停、保存 evidence，离线复核。
2. count=1/2 写入位置/字节数不符（例如 u8 当成 4B 元素、只写前几字节之外的
   canary 被破坏、整个 8B 被覆盖）→ 单元宽度/边界语义不成立。
3. 任一档 ELF/plan/input/expected SHA 不匹配、节点未执行、out 初始化非 0x55
   或只比较部分字节 → 该档证据无效，不算通过。
4. 任何异常（超时、StreamSync/DeviceSync 非 0、无输出、设备异常）→ 按
   AGENTS §7 立即停止并交 lead 离线分析，不重试。

## 6. 本地验证命令与结果

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"

# 生成/自检
tools/mlvenv/bin/python tools/xmnpu_p2_e1_vmem_loop.py --emit --check
# -> P2 E1 artifacts OK; 3 plans/cases; ELF diff 61B; 32/32 words equal

# 新测试（271 checks）
tools/mlvenv/bin/python tools/test_xmnpu_p2_e1_vmem_loop.py
# -> P2 E1 VMEM loop local tests: 271 passed, 0 failed

# guard precheck（无设备）
tools/mlvenv/bin/python tools/xmnpu_guard.py elf artifacts/xmnpu/p2e1/e1_vmem_loop.elf --summary
# -> PASS (errors=0 warnings=0)
tools/mlvenv/bin/python tools/xmnpu_guard.py template --contract counted_loop_v1 artifacts/xmnpu/p2e1/e1_vmem_loop.elf --kernel e1VmemLoop --summary
# -> PASS (errors=0 warnings=0)
tools/mlvenv/bin/python tools/xmnpu_guard.py template artifacts/xmnpu/p2e1/e1_vmem_loop.elf --show-info
# -> FAIL rc=1: TEMPLATE_SHA_UNKNOWN（当前未登记，预期）
tools/mlvenv/bin/python tools/xmnpu_guard.py plan artifacts/xmnpu/p2e1/e1_count0.plan --elf-root artifacts/xmnpu/p2e1 --summary
# -> PASS; count1/count2 同样 PASS; host 三档 PASS

# 回归
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5.py
# -> P-L2a v5 local tests: 278 passed, 0 failed
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v4.py
# -> P-L2a v4 local tests: 174 passed, 0 failed
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
# -> GUARD TEST: ran=204 failures=0 errors=0 skipped=0 -> PASS
```

负例 guard 观测（/tmp 临时目录、无设备，详见 §3 表）：只有 `tma` directive 与
u32 四参 plan 被通用 guard 拒绝；count9/cap4/截断/3 个错误顺序 arg 需要
exact plan 白名单/包装层（本任务已交付提案和本地 validator 拒绝证据）。

## 7. 未决问题（交接）

- 需要 lead 决定是否把 exact ELF SHA/3 plan SHA 登记进 guard，或仅在已审核
  设备脚本里做白名单校验（本任务未改 guard）。
- 窗口执行前确认 runner 的 `out` 初始化与输出文件完整 8B 语义（stock 真机
  证据表明 0x55 且整 buffer 可观测，但候选/runner 组合仍需一次批准窗口）。
- 真机若 count0 失败，首先排除 out 初始化/compare 口径与改名影响；不要重试
  或扩大 count，先停并离线分析。
- E1 的通过标准仅是证明纯 VMEM count=0 安全 + count=1/2 u8 拷贝；TMA in-loop
  仍是后续 E2+ 的独立问题，不能由本候选外推。

— kc-asm（2026-12-24，离线）

## 8. guard 登记与真机单窗结果（2026-12-24，lead）

- **guard 登记（kc-guard3，Team task-14，离线审查）**：`TEMPLATE_ELF_CONTRACTS`
  exact ELF SHA `4d94ea9a…` → `counted_loop_v1`；3 个精确 plan SHA
  （`43c4f2c7…`/`d2fd47cb…`/`062df55f…`）白名单与 ELF binding 均硬门；
  `PLAN_E1_VMEM_SHA`/`PLAN_E1_VMEM_ELF_SHA` 加入 `NONWAIVABLE_CODES`。
  `tools/xmnpu_guard.py` sha
  `e6b83cc4ed0072b3dfcc6af3a7babe034433aa3450bb33115a543b20a82ad47d`；
  `tools/test_xmnpu_guard.py` sha
  `a9f88f8186d4665836fe4d04e9a439b0259c9644788ad3dfc6287b00f0b10fbe`；
  审查笔记 `notes/xmnpu-guard-review-e1-vmem-loop.md` 登记时 sha
  `ca36d3e0bfa696475a1de29b6c54f08fdd011ddac854a1f32f062b23190678ed`；
  本笔记回填后终版 sha `e8a89a594178c5dee14f3eb49056e4dfd29cc773162b4bff86c5e3c06bf9e3a6`
  （见同步记录）。
- **登记后验证（lead 独立复跑）**：template strict `errors=0 warnings=0 infos=1`
  （`waived=0`）、3 个 plan strict `errors=0`；`--check --count 0/1/2` 全 PASS；
  guard **209/209**、preflight **65/65**、E1 静态 **271/271**、E1 runner **17/17**。
  负例（count9、cap4、截断、arg 错序、TMA 注入、u32×2、注释删除、同 basename
  改 ELF）全拒绝，见审查笔记 §4。
- **真机单窗（按 count=0→1→2 串行、每档独立窗口）**：固定 ELF/plan/input/
  expected SHA；持 `.devlock`、`timeout 30`、每次一次执行、失败即冻结不重试、
  不切换计数；runner 完整比较 8B `out[0:8]` 与 expected：

| count | evidence 目录（`artifacts/xmnpu/p2e1_device/`） | out == expected sha256 | adb_rc/rc（秒） | 结果 |
|---:|---|---|---|---|
| 0 | `evidence_e1_count0_20261224_103138/` | `e0b5711a5b1bed6b8669816f9b4d9e2a92805ef2ec987fc98e6dcf9b93de1b5e`（`5555555555555555`） | 0/0（0.103） | PASS |
| 1 | `evidence_e1_count1_20261224_103157/` | `f47c4f46949a1cedf6babeec56b68ab7a87886af399d03ffe7ae7b6a51b77cb4`（`0155555555555555`） | 0/0（0.119） | PASS |
| 2 | `evidence_e1_count2_20261224_103206/` | `b063082908d4a06797726fc3ae49ff56b6c4433cdda3175eb4f11cfa170a02d0`（`0123555555555555`） | 0/0（0.106） | PASS |

  三档 attempts=1、retry=false、health before/after ok、boot_id
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、cleanup rc=0、无 FROZEN。
- **结论与边界**：E1 证明 pinned ELF（32 词 stock copyKernel，改名后 loader）
  在纯 VMEM 条件下 `count=0` 安全早退（out 保持 8B 0x55 canary）、`count=1/2`
  逐字节写 `out[0:count]=in[0:count]`、8B 完整比较；不证明 count>2、TMA/
  f00/f10/setup、loop8 或任何 TMA 计数循环，也不证明通用 M/K GEMM/Gate M2。
  AB2b blocker、S1g 边界与 E0 冻结结论不变。
