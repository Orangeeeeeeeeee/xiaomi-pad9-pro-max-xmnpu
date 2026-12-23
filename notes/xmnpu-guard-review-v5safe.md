# XMNPU Guard 独立审查：P-L2a v5safe 静态链（N=1..8）

- 审查人：kc-guard3（独立复审；离线只读）
- 日期：2026-12-23（Asia/Shanghai）
- 审查范围：`artifacts/xmnpu/p2tmaloop_v5safe/`（1 个 ELF + 8 个 plan + input/expected + index/manifest/audit/stock diff）、生成器/测试、`notes/xmnpu-p2-tmaloop-v5-safe.md`
- 边界：未触设备、未修改 `tools/xmnpu_guard.py`、未 commit。除本报告外，仅按任务要求在 `notes/xmnpu-p2-tmaloop-v5-safe.md` 末尾追加索引（见 §9）。
- 审查时间：2026-12-23 14:30–15:00（Asia/Shanghai）

## 0. 结论摘要

**建议：可登记为 device NOT RUN；链式窗口先 chain1、再 chain2，chain3..8 视前两窗结果分阶段批准。loop8 继续拒绝/保持 offline-only。**

| 对象 | 审查结论 | 说明 |
|---|---|---|
| v5safe ELF `34c7a8f92a7722c3a7ea77ae100575cf5ffd2c319c4bc4f692aff0b57756c0f8` | **可登记** `REVIEWED_P1_ELF_SHA256`（自动加入 baseline ELF 集合），device NOT RUN | 144 words 与已真机 PASS 的 static8 `61bfad37…` 逐词完全一致；ABI/arg/info/`.bss` 一致；未登记 strict FAIL 18 全为 policy-only，无 hard；登记后 strict PASS（18 个 policy findings 被 waived） |
| 8 个 plan（chain1..chain8，8 个 SHA 见 §5） | **可登记** `BASELINE_PLAN_SHA256`，device NOT RUN | 独立解析 8 个 plan 的结构、节点、deps、buffer、arg、shared 均符合 N=1..8 合同；8 个 SHA 与 index/manifest/notes 全部一致。**注意** plan SHA 登记是 waiver，不提供结构/SHA 强制（§7.2） |
| loop8 ELF `940297cf2d261b9575e2885687e24d0ed471ef9ef8de44eb92833dc268ce932e` / plan `ce79ab0e977a9a2abd9d4062be76eca20b200a2c76628eeaa1491cebe9e376c6` | **拒绝，保持 offline-only** | 不加入任何 reviewed/baseline 集合；未登记 guard strict FAIL 13（11 sync + 2 ctrl）；窗口不得使用；不得把 chainN 当运行时计数循环替代品 |
| 需求/几何/expected | **通过** | 输入/expected 均 16384 B，独立 numpy 复算 8 条链全部逐字节一致；8 行全量定义并全量比较，无未定义行；无新增 OOB/负数/未初始化读发现 |

**需作者修正的次要项**：`index.json` 每节点 `node_args` 只列了第一条（A/input）TMA 参数，而不是全部 4 条 arg；plan/guard_contract 本身完整。建议 kc-asm 修正 index/manifest 元数据后再报一次（仅元数据修改，不影响已审 ELF/plan SHA）；不阻塞 P-G1-S1b 之后的本审查登记，但窗口应以 plan 文本和 manifest 的完整 SHA 为准。

## 1. 审查对象与关键证据 SHA

独立复核脚本（一次性，未入库）：`/tmp/kcrev_v5safe/verify.py`（ELF 自解析、plan 解析、SHA 校验、numpy reference）、`/tmp/kcrev_v5safe/neg_final.py`（guard 负例与 waiver 实验）。本审查未 import 作者的 expected 生成器。

| 文件 | SHA256 |
|---|---|
| `artifacts/xmnpu/p2tmaloop_v5safe/probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf`（2664 B） | `34c7a8f92a7722c3a7ea77ae100575cf5ffd2c319c4bc4f692aff0b57756c0f8` |
| `artifacts/xmnpu/p2tmaloop_v5safe/index.json` | `922aa2db4f6acc926216bee05d8554de0e2124d771a1f24171d4ac6a954f11a4`（2026-12-23 15:19 元数据修正后；修正前 `45f717a8…`） |
| `artifacts/xmnpu/p2tmaloop_v5safe/guard_manifest.json` | `4343f04d253ccc7e964a8cb95b26428c60903ea3880c26cfacbbc1cd63cfba25` |
| `artifacts/xmnpu/p2tmaloop_v5safe/counted_loop_audit.json` | `53fefec35c52fb27ce4326527a7fb6788cdfc286159f5a4401757532ae90ec1c` |
| `artifacts/xmnpu/p2tmaloop_v5safe/stock_diff.json` | `c7758dde9f7a53b56afeaa9678c748b4c250ff31b319377fc2715e3817f30926` |
| `artifacts/xmnpu/p2tmaloop_v5safe/word_diff.md` | `44e3aa8089eaf95da5f228d3612267499f63eb36972a2d5423c329a5b4e4ad2d` |
| `tools/xmnpu_p2_tmaloop_v5safe.py` | `fe48b8b5255bbcb3c1f6ac19c62e1f916d846e8def4a4043760cf8c380730ca9` |
| `tools/test_xmnpu_p2_tmaloop_v5safe.py` | `dc18ab01f5e52cbbe5c29bb5347c60b891b27bf72cf1c515f4262d2df6c45c01` |
| `notes/xmnpu-p2-tmaloop-v5-safe.md`（198 行，索引追加前） | `ccdb3ea07aeab9d7450350b2c576d67bcccd0d9a7c1ef41858dd50c92f825840` |
| 参考：static8 已 device PASS ELF | `61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde` |
| 参考：loop8 冻结 ELF / plan | `940297cf2d261b9575e2885687e24d0ed471ef9ef8de44eb92833dc268ce932e` / `ce79ab0e977a9a2abd9d4062be76eca20b200a2c76628eeaa1491cebe9e376c6` |

- 8 个 plan、8 个 input、8 个 expected 的实际文件 SHA256 均与 `index.json`、`guard_manifest.json`、notes §2 一致（独立 `sha256` 复核，全部 `PIN_CHECK_OK`）。
- `guard_manifest.json` 状态：`REVIEW_REQUESTED_NOT_REGISTERED`；`device_allowed=false`、`device_verified=false`、`offline_only=true`；`allowed_counts=[1..8]`；loop8 为 `rejected_runtime_loop`，不得登记。
- 可复现性测试：`tools/test_xmnpu_p2_tmaloop_v5safe.py` → **1189 passed, 0 failed**；`tools/xmnpu_p2_tmaloop_v5safe.py --stock-check`、`--check`、`--audit` 均 exit 0。

## 2. ELF 独立复核

### 2.1 与 static8 的逐词/结构一致性

- 144 words（1152 B `.k_text.ProbeTmaLoopV5ChainF32`），与 static8 `probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf` 的 144 words **逐词完全相同（0 字节差异）**；ELF 2664 B。
- 除 kernel/module 名与符号外，sections/ABI/info/arg/`.bss` 一致：`.bss` 大小 `0x20000`；`.k_text*`、`.k_abi*`、`.k_info*`、`.k_arg*`、`.dsmem` 符号与 static8 相同。
- ABI（原始 hex `1c0b00012026000018000000`）：sreg=28、vreg=11、dsmem_units=128、control=0x2620、mode=0x18；`.k_info` word2=7；`.k_arg` 原始 `0003020304020502`（4 个参数，顺序与 plan 的 `tma`,`tma`,`u32`,`u32` 一致）。
- `.dsmem` 符号：存在，大小 `0x20000`（3 个符号条目，与 static8 相同）。本链不再出现 S1/S1b 的 `.dsmem` 符号缺失问题；loader 语义仍是使用 `.k_abi w0` 的 dsmem，二者一致。
- 指令 histogram（144 words）：`0x602×26, 0x702×25, 0xd20×23, 0xd60×16, 0xd40×13, 0xd00×12, 0xa00×8, 0xa20×8, 0xc00×4, 0xd44×2, 0x502×2, 0xd4c×2, 0x700×1, 0xf00×1, 0xf10×1`。

### 2.2 控制流与危险面

- **没有** `d00/06`、`d4c/02`、`d02`、`d54`、`d40/02` 等新控制流/回边；`d44` 只有 2 条（words 8 与 106），均为 **向前** 分支（位移 +23/+24 words；guard 的 PC-relative 语义，目标在 `.k_text` 内），与 static8 完全一致，属 stock-inherited early-exit 结构。
- `d4c` 只有 2 条 words 34、102，均为 `d4c/06` marker（guard policy finding 来源）；`d54` 无；`d02` 无。
- `d60` sync 16 条（words 14,30,32,33,62,67,72,77,82,87,92,97,100,101,112,129），guard 全部归为未验证 sync 变体（policy-only）。与 static8 完全一致。
- `d00` 家族有 12 条（b4=0x20/0x21/0x23；无 b4=0x06），但与 static8 完全相同；**不是新增的 d0/d00 指令**。本审查确认没有新增危险 opcode；不要把“与 static8 相同”误读为“ELF 中不存在 d00 指令”。
- 没有 store wait、未知同步变体、非法 TMA 描述符、负 offset、别名/覆盖、越界写或新的未初始化读。TMA box 为 `512×8×1` f32 = 16384 B；`a00` 共 8 次 load、`a20` 共 8 次 store（与 static8 同），每次 512 个 f32，覆盖 8 行 output。
- `.bss=0x20000` 与 plan `shared=0x20000` 一致；所有 buffer 在 plan 中 `zero` 初始化。本审查未发现比 static8 新增的内存危险面；多节点资源风险见 §7.1。

### 2.3 Guard 未登记 strict 结果

命令（审查时仓库未登记 v5safe）：

```bash
tools/mlvenv/bin/python tools/xmnpu_guard.py elf artifacts/xmnpu/p2tmaloop_v5safe/probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf --no-waiver
tools/mlvenv/bin/python tools/xmnpu_guard.py plan artifacts/xmnpu/p2tmaloop_v5safe/pl2a_v5safe_chain1.xkg --elf-root artifacts/xmnpu/p2tmaloop_v5safe --no-waiver
```

- ELF：strict `FAIL`，`errors=18`（2 个聚合 finding：`ISA_CTRL_UNVERIFIED` count=2 + `ISA_SYNC_UNVERIFIED` count=16），`warnings=0`，`infos=1`，`waived=0`。命令输出原文：
  - `d4c/06 control form at 0x110 is not decoded (gaps G-03)` ×2
  - `unverified sync/barrier pattern at 0x70 ... observed d60 variant ... (gaps G-04)` ×16
- plan chain1/2/8：strict `FAIL`，`errors=18`（同样 2 个 policy finding，count=18），`infos=0`、`waived=0`。
- 没有 hard error；普通模式（默认 waiver）在未登记状态下与 `--no-waiver` 结果相同（因为 SHA 未命中集合）。`--lax` 可将 policy 降级通过（仅用于离线 triage，不适合作为设备门禁）。
- `loop8` 未登记：ELF/plan strict FAIL 13 errors（11 sync + 2 ctrl）。本次窗口不得把 loop8 加入集合或使用。

## 3. Plan / graph 独立复核

### 3.1 8 条链的 SHA 清单与几何

| N | plan 文件 | plan SHA256 | input SHA256 | expected SHA256 |
|---|---|---|---|---|
| 1 | `pl2a_v5safe_chain1.xkg` | `258069f47d6acd71a333565a0704cdc456e028fed8bf2416e64d61470aa25e4d` | `77a270f6900e8d09f34ba5c428a062276a26f4f651085203e886169656c5dc71` | `9a406d1698726507b5140cb2b40509c3ae1838a3bc11e2ea5a524e7caf0c4d5c` |
| 2 | `pl2a_v5safe_chain2.xkg` | `d93ea5d1070cd4e98b3d0c9625d0490d37e155f6f56e83d34ba6842b74553454` | `0f4a593b0a44cd0f052a16adf63d9af822c38fb33c406502452f456f1756e816` | `a1faee8d45c7c417914c11c4b6069ebd76032cdd9636417cfc8c0b7dd207556c` |
| 3 | `pl2a_v5safe_chain3.xkg` | `fe9c24337f26e9dab325ba554a87f686b82e9bacb137c1571c5fe581b12600a8` | `ed5cba3b7baacbed9478a2844bbf475fbf65c96171302a66c89ba6a3a61d1e83` | `141ca349d710d39826fc7e69f4105ae2523e0a45029e9cde994adb7514ce1703` |
| 4 | `pl2a_v5safe_chain4.xkg` | `7ac92710ec6936612c3a7742c550f6fb48e2057cfae82a085893100a828d9610` | `1252f67a1cc05c355a6adcd2f7c19193082584f0dacad6858bbebaeab4347fea` | `b1b547ee3623530eab3f7737e8f80785a88b7974478f1fe201cabfc292e91d56` |
| 5 | `pl2a_v5safe_chain5.xkg` | `0ff789b53a82a3a3c3ef51ec1cce17d1309bdf4da5db3a46df8b60ecbb0afd46` | `9f8daf2aa43581e98085fc0fe49ac506fe99d7503f231f18b9ac87129055b7f8` | `a25ddfdf6ccdeb59e7ad9a6e0e970f684a628bcdcd146721b86af66c085b24f6` |
| 6 | `pl2a_v5safe_chain6.xkg` | `59f44c66fa0b7fae70a511316be643227d38bc1d9d8da395964c268a02790320` | `9cd5c7fdfd59929cdaf6354f7462572ae522b383580cb47a9c37d7e6f032af77` | `0f1b201216165fe3a7e5878b265fa0bf683e8c9a4735f6170bfed3071ef22307` |
| 7 | `pl2a_v5safe_chain7.xkg` | `40b4f9b4637316bfff68d3a28822cf7ab748809483600f04cca7e2c5d4eda5e0` | `0347feea53a46b2beb8aac01bb2b7bb6129c4a23c7cb0e77d9a3fccd14533b93` | `c6dec91db92604cf05d1ea6c316ae76cc248655e6b346358e52435ab5ff09453` |
| 8 | `pl2a_v5safe_chain8.xkg` | `1155d3ab0c205ce84f30a3d958cc592aed7a55773dc230a6c0a10abba1b8c27a` | `78fab0324b6f3a3788b9c787af5fdf98dbf0020a50aaeea1793e547ef3f306b8` | `8054f25ac66b172610558e99447108e96941556d078e185634a101b19640a797` |

- 结构：N=1..8 分别为 `pl2a_v5safe_chainN.xkg`；每个 plan 有 N 个 node `n0..n{N-1}`、N+1 个 buffer `b0..bN`；每个 node 共用同一个 ELF/kernel `probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf` / `ProbeTmaLoopV5ChainF32`。
- 每个 node 的 arg 顺序严格为：
  1. `arg=tma:b{i}:3:0:512,8,1:512,8,1,1:512,8,1,1`（A/input，slot0）
  2. `arg=tma:b{i+1}:3:1:512,8,1:512,8,1,1:512,8,1,1`（C/output，slot1）
  3. `arg=u32:0`
  4. `arg=u32:0`
- `deps=n{i-1}`（i>0）；`block=512 dispatch=1 traversal=0 shared=0x20000`；buffer 大小 16384 B、`zero`；input 加载到 `b0`，output 在 `bN`。
- 没有 `arg=u64:1` 运行期 count；N 由节点数/编译期常量表达（1..8）。这与 loop8 的运行时计数循环不同；不存在 count 上界/零次保护以外的运行时语义问题。
- 独立解析验证：8 个 plan 均 parse/结构检查通过（节点数、deps、buffer、arg、shared、block/dispatch/traversal 一致）；生成器 `check_plan` 还强制 exact arg 顺序与 buffer 几何（`tools/xmnpu_p2_tmaloop_v5safe.py:276-359`）。
- 8 个 plan 的实际 SHA 与 `index.json`、`guard_manifest.json`、`notes/xmnpu-p2-tmaloop-v5-safe.md` §2 一致；input/expected 16 KB 内容的 SHA 也一致。
- **元数据缺口**：`index.json` 的 `chains[N].node_args` 只包含每个节点的第一条 TMA arg；完整参数以 plan 文本/`guard_contract` 为准。需要 kc-asm 修复该字段（或改名为 `node_args_first`）；不改变已审 ELF/plan SHA。
- 负例覆盖（作者测试 + 独立检查）：`tools/test_xmnpu_p2_tmaloop_v5safe.py` 的 1189 项通过，包含 count=0/-1/9/16/bool/float/str/None 的拒绝、18 个 plan 变异、static8/截断/空/文本翻转变异、loop8 audit 与 manifest 的 forbidden 标记。独立调用 `check_plan(9, 9-node-plan, …)` 拒绝（`count=9 exceeds bounded maximum 8`）；把 loop8 ELF/kernel 代入 chain1 plan 被 `check_plan` 拒绝（kernel 名不匹配）。测试中未见对 `BASELINE_PLAN_SHA256` 的 guard-level 断言；计划窗口前建议补上（§8）。
- 共享资源：每个 node `shared=0x20000`（128 KiB）；N=8 时 9 个 buffer 共 144 KiB，若节点共享/DSMEM 不复用，则峰值上限 8×128 KiB + 144 KiB = 1168 KiB。guard 只按 node 校验 `shared`，不验证 N 倍总量；实测 guard 对 9-node plan 也通过（见 §6.2）。runner 是否复用同一 ELF 实例/shared 尚未真机验证。

## 4. Expected 独立复核

独立 numpy 参考（不 import 作者生成器）：

```python
def ref(x, n):
    y = x.astype("<f4").copy()
    for _ in range(n):
        y = (y + np.float32(1.0)).astype("<f4")
    return y
```

（等价于每节点 float32 舍入的 `+1.0`；chain1 即 `x+1.0f`。）

- 8 条链的 input/expected 均 **16384 B = 8×512 f32**；将 input reshape 为 8×512 后独立计算，与 expected **逐字节一致**（`<u4` bitwise compare）。
- 所有 expected 值 finite；8 行全部有定义、全部参与比较（无 S1b 的那种 rows1..7 未定义/仅比 row0 情况）。因此窗口应比较完整输出 16384 B，而非只比 row0。
- 与“直接 x+N”的差异元素数（证明必须按节点逐次 float32 舍入，不能只算 x+N）：N=1 为 0；N=2..8 分别为 183、199、243、326、317、408、428（共 4096 个 f32）。这与 tie-even 舍入传播一致。
- 结论：expected 语义正确，公式表述与文件一致；没有发现 expected 算错或几何假设矛盾。窗口必须以 `chainN.expected.bin`（完整 16 KB）逐字节比较。

## 5. Plan 登记建议与 guard 语义（重要）

### 5.1 登记清单

**按既有流程（推荐，如 lead 要求使用 guard plan baseline）**：

- 加入 `REVIEWED_P1_ELF_SHA256`（审查时 `tools/xmnpu_guard.py:694`，static8 条目位于 `:714-715`；其 SHA 自动进入 `BASELINE_ELF_SHA256` 的 union，`:1269`）：
  - `34c7a8f92a7722c3a7ea77ae100575cf5ffd2c319c4bc4f692aff0b57756c0f8`
  - 推荐注释：`P-L2a v5safe static chain; 144 words == device-PASS static8 61bfad37…; device NOT RUN; guard review notes/xmnpu-guard-review-v5safe.md; guard §9.52`
- 加入 `BASELINE_PLAN_SHA256`（审查时 `tools/xmnpu_guard.py:1284`；static8 plan 条目位于 `:1295`）。**8 个 plan SHA 全部列在 §3.1 表格**，建议在 static8 条目之后、按 chain1→chain8 顺序附注释 `v5safe chainN; device NOT RUN; index/guard_manifest pin; review notes`。
- **不要**加入 loop8 ELF `940297cf…` 或 loop8 plan `ce79ab0e…`；不要改动 static8、S1b、S1/S2 的 DEVICE_FAILED/frozen 条目；不要删除任何现有条目。8 个 SHA 均为完整 SHA；加入仅影响精确匹配，不会覆盖其他文件（SHA 集合匹配方式为完整 256-bit 精确比较，非名称/前缀）。

**更小豁免/更强完整性的备选**：只登记 ELF，不登记 plan SHA。实测在 ELF 已登记、plan 未登记时，8 个合法 plan 的 strict 校验仍 PASS（waived=18）；plan 可用 manifest/index 中的 SHA 做窗口 pin。若采用此备选，仍必须在报告/§9.52 记录原因，并在窗口脚本中逐字节校验 plan SHA。两种方案在 guard 合法性上均可；区别在 §7.2 的 waiver 语义，*推荐 lead 至少明确选择其一*。

### 5.2 登记前/后 guard 结果（实测）

在 `/tmp/kcrev_v5safe/neg_final.py` 中以内存方式模拟（不改仓库）登记 8 个 plan SHA 与 ELF SHA；输出保存在 `/tmp/kcrev_v5safe/neg_final.out`：

| 状态 | ELF strict | plan chain1 strict |
|---|---|---|
| 未登记（当前） | FAIL 18 | FAIL 18 |
| 仅登记 ELF | PASS（errors=0, waived=18, infos=1） | PASS（errors=0, waived=18） |
| **仅登记 plan SHA（ELF 未登记）** | 仍 FAIL 18（direct ELF） | **PASS（errors=0, waived=18）** |
| ELF + 8 plan 全登记 | PASS | PASS（waived=18） |
| ELF + 8 plan 全登记，`--no-waiver` | FAIL 18 | FAIL 18 |

- 这说明 **plan SHA 登记本身能把嵌入 ELF 的 policy findings 一起 waiver**（plan 校验路径），即使 ELF 自己的 SHA 未登记；这是本审查用正确 144-word 偏移重测确认的。不要把 plan baseline 当作“无风险审计记录”。
- 反向：仅 ELF 登记时，修改过的 ELF（未登记 SHA）在 plan 校验中仍会 FAIL（见 §6.2），因为 ELF waiver 是按实际文件 SHA 查找，而 plan 没有 waiver 可用。故**如果目标是让 plan 校验能拦住未登记 ELF，应选择只登记 ELF**。
- 权威 CLI 结果（未登记，当前仓库）：见 §2.3；`--no-waiver` 与默认 strict 在未登记时一致。
- `tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/p2tmaloop_v5safe/probe_...elf --elf-root artifacts/xmnpu/p2tmaloop_v5safe` 与对 `pl2a_v5safe_chain1.xkg` 的 preflight 均因未登记的 18 个 policy findings 而 FAIL；没有出现其他错误类别。登记后应以 `--allow-waiver` 复跑并留 exit=0 记录（preflight 默认不豁免，不能不带 `--allow-waiver` 就声称通过）。

## 6. 负例检查（guard 实测）

### 6.1 代码级变异

在正确 `.k_text` 文件偏移 0x180（144 words，非 section 头部）上构造变异，保存于 `/tmp/kcrev_v5safe/neg_final_work/`；未改仓库。结果：

| 变异 ELF（SHA） | 直接 ELF | plan（ELF 登记、plan 未登记） | plan（ELF+plan 登记） |
|---|---|---|---|
| 计算/字段变异 word63，SHA `8ba5951f…` | FAIL 18（policy） | **FAIL 18**（拦住了） | **PASS waived=18**（被 plan waiver 掩盖） |
| 把 16 条 d60 改为 canonical、2 条 d4c/06 marker 改 NOP（policy-clean），SHA `87aae941…` | **PASS（errors=0）** | **PASS（errors=0）** | **PASS（errors=0）** |
| word63→`0x8000000000000000`（unknown），SHA `f57161a7…` | FAIL 19（16 sync+2 ctrl+1 `ISA_VMEM_UNVERIFIED`，均 policy） | **FAIL 19** | **PASS waived=19** |

- 结论1：guard 是 **waiver-only**，不是 allowlist；手工生成一个 policy-clean 的变异 ELF，直接 `validate_elf` 会 PASS（因为所有 policy findings 消失）。设备窗口必须通过 SHA pin、manifest、独立 expected 与 guard 之外的检查保护；不能把 “guard 登记了” 当作 SHA 强制。
- 结论2：登记了 plan SHA 后，plan 校验会把嵌入 ELF 的 policy findings 全部 waiver（包括未登记 SHA 的变异 ELF）。**窗口必须逐项校验 ELF SHA 和文件内容，不可仅依赖 plan guard PASS。**
- 未知 opcode 在当前 guard 中被归入 policy（`ISA_VMEM_UNVERIFIED`），不是 hard；这进一步说明 guard 的 `--strict` 通过不等于模板安全。本次的结论仍建立在“代码与 static8 逐词一致 + static8 真机 PASS”上。

### 6.2 Plan 变异（ELF 已登记、原 plan SHA 未登记）

| plan 变异 | guard 结果 | 说明 |
|---|---|---|
| 删除 chain2 的 `deps=n0` | **PASS**（waived=18） | guard 不校验 N 节点链依赖完整性 |
| `deps=n0`→`deps=n9` | FAIL 1（`PLAN_DEP`） | 不可解析依赖会拦 |
| `buf b2 16384 zero`→`8192` | **PASS** | 不校验 chain 几何/box 与缓冲覆盖 |
| `shared=0x20000`→`0x10000` | **PASS** | 不校验 shared 与 ELF `.bss` 一致 |
| chain1 in-place（输出写入 b0） | **PASS** | 不校验 in-place/别名 |
| loop8 ELF/kernel 代入 chain1 plan | FAIL 15（`ABI_ARG_COUNT_EXTRA`/`ABI_PARAM_SIZE`/policy） | 被 ABI 检查部分拦住；作者 `check_plan` 也会拒绝 |

- 作者生成器的 `check_plan` 对 exact args/box/buffer/shared/deps 做得更严；1189 项测试已覆盖这些负例，并有对 loop8 的审计。**但 guard 的通路并不能替代**；窗口必须先跑 `xmnpu_p2_tmaloop_v5safe.py --check`，并以 `index.json`/`guard_manifest.json` 的 SHA 为 pin，再运行 runner。
- 独立 `_validate_count`/`gen_plan(9)` 检查：N=9 被拒；`check_plan(9, 9-node plan, …)` 也被拒（`count=9 exceeds bounded maximum 8`）。当 plan 的 N 与节点数/chain 语义不符时，必须拒绝，不得与 guard 的 generic 通过混淆。
- 8 个 plan 的 SHA 与现有 guard 集合均无重复；若在 `--elf-root` 下找不到 ELF，guard plan 会报 `ABI_ARG_COUNT_EXTRA`/`ABI_PARAM_SIZE` 等；loop8 仍非 reviewed；不要通过重命名绕过。

## 7. 残留风险与必须/建议修正

### 7.1 多节点真机风险（最大剩余风险）

- 单节点 static8 已设备 PASS（evidence `artifacts/xmnpu/p2tmaloop_v5/evidence/evidence_20261223_132237/result.json`：out SHA `06d97fbc…`，16384 B，guard PASS，preflight_ok=true，timeout 30 s，health/cleanup 正常，loop8 never_executable）。v5safe ELF 只是其改名/重 SHA，单节点语义相同。
- 但 v5safe 的核心是 N 节点串行链：同一 ELF 多次实例化、节点间 buffer 依赖、共享 ELF 的 per-node shared/DSMEM 分配、plan 调度器对 N=2..8 的支持均未真机验证。resource 上限见 §3.1：N=8 时 9 个 buffer 144 KiB + 8 个节点各 `shared=0x20000`（最多 1 MiB）；是否复用底层内存必须由 runner preflight/真机资源监控确认。
- 窗口顺序必须严格串行且分阶段：
  1. **chain1**：仅新 ELF/plan 名，语义/规模同 static8（buffer `b0`→`b1`）。若 PASS，才批准下一窗。
  2. **chain2**：`b0`→`b2`，2 节点共享同一 ELF；验证调度/实例化/shared 复用。若 PASS，才考虑 chain3..8（建议每次单独窗口；不要一次批量并发）。若任一窗异常，立即停、保留证据、离线分析，不重试。
- 窗口前由 lead 注册/批准；每个窗口持设备锁，`timeout 30`，运行前后检查 boot_id/uptime/uid，单次执行，清理 remote 目录。输出完整 16 KB 与 `chainN.expected.bin` 逐字节比较。runner 模板见 `notes/xmnpu-p2-tmaloop-v5-safe.md` §7；chain1 用 `--in-file b0:chain1.input.bin --out-file b1:chain1.expected.bin`，chain2 用 `... --out-file b2:chain2.expected.bin`。
- loop8 继续拒绝：不得登记、不得用于窗口；N 不可变的多节点链不可被宣传为 loop8 的运行时替代；若未来改运行时循环，需重新审查。

### 7.2 guard/元数据建议（不阻塞本次登记）

1. **作者**：修复 `index.json` 的 `chains[N].node_args`（当前只列第一条 TMA arg；应列全 4 条或改名），可同时更新 manifest 的元数据。仅改 JSON，不影响 ELF/plan SHA；修正后建议补一条自检测试。
2. **作者/测试**：给 `tools/test_xmnpu_p2_tmaloop_v5safe.py` 增加显式 negative：把 loop8 ELF/kernel 代入 chain plan 必须被 `check_plan` 拒绝、N=9 plan 必须被拒（后者已有 gen_plan 检查）；若测试断言 manifest 的 guard 状态，登记后同步状态。
3. **lead/guard**：增加 v5safe 的 guard 注册回归（建议扩展现有 `tools/test_xmnpu_guard_gemm_v5_registry.py`，现有 7 个测试；新增表项 + 3 个断言，或新建 `tools/test_xmnpu_guard_v5safe_registry.py` 并接入 QA）：
   - v5safe ELF + 8 plan 在登记后 strict PASS（ELF waived=18；plan waived=18）；
   - `--no-waiver` 仍 FAIL（18）；
   - loop8 ELF/plan 仍不在 reviewed/baseline 且 FAIL；S1b/static8/S1/S2 集合不变；
   - 如 guard 不接受新模板，至少验证 `check_plan`/manifest/窗口 pin。
   `tools/test_xmnpu_guard.py` 的现有 184 个测试**未发现对集合长度的断言**，登记 1 个 ELF + 8 个 plan 不会改变既有固定 corpus 的计数断言；但应全量重跑。`tools/test_xmnpu_preflight.py` 65/65 同样应重跑。
4. **guard 语义（后续强化）**：`BASELINE_PLAN_SHA256` 的 waiver 会掩盖嵌入 ELF 的 policy findings（本审查负例证实）；建议后续让 plan 校验要求 ELF 自身 SHA 也已登记，或禁止 plan waiver 降级 ELF hard/policy findings。当前审查不作 guard 代码修改。
5. **窗口脚本**：任何情况下都应在运行前校验 `sha256(ELF)`（`34c7…`）、`sha256(plan)`（§3.1 表格）以及 input/expected SHA；不要只凭 `guard plan` PASS 派发。四个 buffer 名称/输出 buffer 要按 plan 的 `b0`/`bN` 检查，不能沿用 static8 的 `a`/`c`。

## 8. 登记后必须执行的回归/门禁命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_guard.py                 # 审查时 184 passed
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py            # 审查时 65 passed
tools/mlvenv/bin/python tools/test_xmnpu_guard_gemm_v5_registry.py  # 审查时 7 passed
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5safe.py     # 1189 passed
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe.py --check
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe.py --stock-check
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_v5safe.py --audit

# 登记后的 strict 门禁（示例；期望 ELF PASS waived=18、plan PASS）
tools/mlvenv/bin/python tools/xmnpu_guard.py elf artifacts/xmnpu/p2tmaloop_v5safe/probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf
for n in 1 2 3 4 5 6 7 8; do
  tools/mlvenv/bin/python tools/xmnpu_guard.py plan artifacts/xmnpu/p2tmaloop_v5safe/pl2a_v5safe_chain${n}.xkg --elf-root artifacts/xmnpu/p2tmaloop_v5safe || exit 1
done
# preflight 默认不豁免；已审查链必须显式 --allow-waiver，并核对 waived 输出
tools/mlvenv/bin/python tools/xmnpu_preflight.py artifacts/xmnpu/p2tmaloop_v5safe/pl2a_v5safe_chain1.xkg --elf-root artifacts/xmnpu/p2tmaloop_v5safe --allow-waiver
```

- 建议在窗口前生成/核对 `guard_manifest.json` 的 SHA 表和 `index.json`；若 lead 选择只登记 ELF（§5.1 备选），上面的 plan strict 仍应 PASS，且 `--no-waiver` 对 ELF/plan 都应 FAIL 18；窗口脚本另行校验 plan SHA。
- 设备窗口不在此审查范围；由 lead 批准后按 §7.1 执行。

## 9. 文件与索引

- 本报告：`notes/xmnpu-guard-review-v5safe.md`
- 索引：已在 `notes/xmnpu-p2-tmaloop-v5-safe.md` 末尾追加，指向本报告、登记建议、chain 窗口顺序与已知 guard 缺口。
- 仓库内本次仅新增/修改上述 review notes 与 v5safe notes 索引；未修改 `tools/xmnpu_guard.py`、ELF/plan、测试或其他现有文件，未 commit。
- 临时复核脚本/输出（不入库）：`/tmp/kcrev_v5safe/verify.py`、`/tmp/kcrev_v5safe/neg_final.py`、`/tmp/kcrev_v5safe/neg_final.out`、`/tmp/kcrev_v5safe/guard_neg.py` 等。


## 10. 后记（2026-12-23 15:19，lead 同步）

- kc-asm 修正 `index.json`：`chains[N].node_args` 改为每节点完整 4 条 arg 的嵌套列表，保留 `node_args_first`/`node_args_flat`，`check_artifacts()` 增加与 plan 文本对齐的自检；重新 `--emit` 后仅 index.json 变化，新 SHA `922aa2db4f6acc926216bee05d8554de0e2124d771a1f24171d4ac6a954f11a4`，`guard_manifest.json`、8 个 plan、ELF、input/expected 的 SHA 均未变（已审结论不变）。
- lead 已按 §5.1 登记 ELF `34c7a8f9…` 与 8 个 plan（guard §9.52），并新增 `tools/test_xmnpu_guard_v5safe_registry.py` 6/6；plan waiver 缺口与窗口必须独立 pin 的结论不变。
- kc-asm 单窗设备脚本 `tools/xmnpu_p2_tmaloop_v5safe_device.py` 初稿把 runner pin 写成旧仓库 `6cccfb7a…`；lead 15:21 在设备锁下实测远端 `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` 为 `ae37d85a…`（171072 B，与 v5 static8 PASS 窗口同一二进制），已改脚本 pin 为 `ae37d85a…`，repo 副本仅作信息记录（`tools/npu/out/xmnpu_kgraph_run` = `6cccfb7a…`，不推送/不使用）。24 个 mock 测试仍 OK、`--check --variant chain1` PASS。
