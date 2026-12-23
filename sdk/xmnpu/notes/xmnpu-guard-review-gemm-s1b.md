# xmnpu 守卫独立审查报告：P-G1-S1b（几何匹配静态 K=1 对照）

- 日期：2026-12-23
- 审查方：kc-guard3（独立复核，不照抄作者结论）
- 范围：`artifacts/xmnpu/p2gemm_static/s1b/` 的 ELF、plan、input、expected、meta 与 `notes/xmnpu-p2-gemm-static.md` §13；核对 guard strict/no-waiver、逐词/ABI/TMA/几何、独立 numpy 参考、负例与登记建议。
- 约束：**纯离线只读**；未触 adb/设备/push；未修改 `tools/xmnpu_guard.py`、`tools/xmnpu_p2_gemm_static.py`、其他测试；未 commit。
- **结论：可登记为离线 `device NOT RUN` 候选。** 未登记时 strict FAIL 仅来自既有的 policy-only 缺口（10 sync + 2 ctrl）；把 ELF SHA 加入 `REVIEWED_P1_ELF_SHA256` 后 strict PASS（waived=12）。不构成真机已验证结论；窗口前仍须 lead 审批与脚本 pin。无阻塞性的 ELF/plan/expected 元数据错误。

## 1. 审查对象与 SHA（实测，SHA256SUMS 全 OK）

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `artifacts/xmnpu/p2gemm_static/s1b/probe_ProbeGemmOuterStaticK1bF32_b9c8850e50.elf` | 2104 | `b9c8850e5060463022b9866e01b52f06fa2c373b452e4d164a6b6ba8b00cc233` |
| `artifacts/xmnpu/p2gemm_static/s1b/gemm_static_s1b.xkg` | 582 | `1d0d0f7d5cf87d85408448dda6b69b6f93ca148db7342bdb60cea831ac476ce3` |
| `artifacts/xmnpu/p2gemm_static/s1b/gemm_static_s1b.input.bin` | 16384 | `a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130` |
| `artifacts/xmnpu/p2gemm_static/s1b/gemm_static_s1b.expected.bin` | 2048 | `6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181` |
| `artifacts/xmnpu/p2gemm_static/s1b/meta.json` | 10127 | `1701668add276a59c200cdd6f3f9b1d970e625c2be70e83e67667dfa3d761f2a` |
| `artifacts/xmnpu/p2gemm_static/s1b/SHA256SUMS` | 463 | `8d1b93221f94b8aced9b0d2f01248fb41a06e5ca8aeb18833066773d0043b578` |

`meta.json` 的 `sha256`、`plan_sha256`、`input_sha256`、`expected_sha256` 均与上表一致；`device_verified=false`；`contract.geometry` 与顶层 `geometry` 一致。`elf_sha256` 字段为 `null`，完整 ELF SHA 在 `sha256` 字段（`tools/xmnpu_p2_gemm_static_device.py:335` 读取的也是 `sha256`），属可选的元数据清理项，不阻塞登记。

## 2. ELF 独立解析

### 2.1 结构/ABI/符号

| 字段 | S1b | S1（冻结） | v5 static8（device PASS） |
|---|---|---|---|
| 大小 / text | 2104 B / 80 词（640 B，`.k_text`@0x180） | 80 词 | 144 词 |
| `.bss` | `0x20000` | `0x20000` | `0x20000` |
| `.k_abi` | `1c0a00012026000018000000` | 同 | `1c0b00012026000018000000`（vreg=11） |
| `.k_info` | `000000000000000007000000`（word2=7） | 同 | 同 |
| `.k_arg` | `000302030403`（3 项） | 同 | `0003020304020502`（4 项） |
| kernel / module | `ProbeGemmOuterStaticK1bF32` / `probe_p2_gemm_static_s1b.mida` | S1 名 | `ProbeTmaLoopV5Static8F32` |
| `.dsmem` 符号 | 缺失（`readelf -s` 仅 3 个符号：module/kernel） | 同，缺失 | 有 `llvm.xmnpu...` OBJECT@0x20000 |

- ABI 解析：ABI/sreg/vreg/dsmem 与 S1 逐字节相同；info 与 S1/static8 相同；3 个 arg 槽位 `[0x300, 0x302, 0x304]` 与 plan 的 `tma:inp`、`tma:out`、`u64:1` 一致。
- `.dsmem` 符号缺失**与 S1 相同**，不属于 S1b 新引入差异。当前 loader 从 `.k_abi` 读取 dsmem 属性（旧审查与 §9.47 已记录）；guard 也不以该符号为门禁。**结论：本项不是 S1b 的根因；仍列为残余风险，不应因此拒绝登记。**
- `.bss=0x20000` 覆盖 plan 的 `shared=0x20000`；A 窗口在 0，C 窗口在 0x10000，写域至 0x13fff，均在 `.bss`/shared 内。

### 2.2 逐词核对

- `S1b words == S1 words`：80 词完全相同（含 word8 count read、P-G1 单外积、post、C_SETUP、EXIT）；S1b 与 S1 的差别只在 ELF 名、kernel/module 名与 plan/input/expected，不在指令字。
- 与 static8 的共有片段逐词相同：`words[0:8]`（stock prologue）、`words[9:34]`（A_SETUP）、word34（`d4c/06` marker）、`words[55:79]`（C_SETUP 24 词，对应 static8 `words[107:131]`）。这正是“几何/stock skeleton 对照”的意图。
- 差异：S1b word8 为 `0xD02FAF1300006004`（count read，`d02/13`），static8 word8 为 `0xD44F7F0200000017`（d44 early-exit）；S1b 无 static8 的 8 行 ABS→ADD 体，也无 8 行属性；S1b 总长 80 词。
- 控制流/危险面：
  - 无 `d44`、无 `d4c/02`、无 `d54` 分支/回边；只有 `d4c/06` marker 2 条（word34、word54）+ EXIT（word79 `D400000100000000`）。
  - 无 `d4c/0d`/`d4c/0f` 等同步变体；无未解码控制流。
  - D0 family 字 11 条（索引 6、12、15、17、18、31、58、61、63、64、78），b4 仅 `0x20/0x21/0x23`，**无 `d00/06`**；D60 同步 10 条；D02/13 仅 1 条（word8 count read），不存在 count 更新（无 `0xD02FAF130000C004`）。
  - 全部 80 词均被 guard 识别；唯一 unknown/未验证类别来自上述 policy-only 同步/控制 marker。无 `d00 family` 未解码指令。
- 结论：**无回边/循环/非法控制流；无 OOB；无未初始化的 A 行读取**（A 8 行由 TMA 先装载，kernel 只用 row0/row1；row0 常量，row1=B）。

## 3. plan、几何、TMA 与预期值

### 3.1 plan 与几何

- plan 4 条注释 + 两条 buf + 单 node：
  - `buf inp 16384 zero`，`buf out 16384 zero`；
  - `arg=tma:inp:3:0:512,8,1:512,8,1,1:512,8,1,1`（A box=512×8 f32，16384 B）；
  - `arg=tma:out:3:1:512,8,1:512,8,1,1:512,8,1,1`（C box=512×8 f32，16384 B）；
  - `arg=u64:1`，`block=512 dispatch=1 traversal=0 shared=0x20000`。
- **buffer 尺寸/几何一致**：input 16384 = 8×512×4，output 16384 = 8×512×4；A/C box 均 8 行；`shared=0x20000` 覆盖 `0x10000 + 8×512×4 = 0x14000`；C 写域 0x10000..0x13fff、A 读域 0..0x3fff 不重叠；无负 offset；无超大 TMA box。
- **哪一行被写**：kernel 只计算 C row0；C TMA 8 行 store 会从 shared 拷贝 rows1..7（未定义）到 output buffer，覆盖 buffer 的 16384 B 范围，但不越界；`meta.contract` 声明 `compared_output_rows=[0]`、`undefined_output_rows=[1..7]`、`expected_bytes=2048`、`compare.bytes=2048`。**只比较 `out[0:2048]` 的声明充分且与 plan/内核一致**；下游不得使用 rows1..7。
- **A 行使用**：TMA 加载 8 行（kernel A rows loaded unused `[2..7]`）；kernel 的 A_SETUP 用 `a00 T=4`（row1，B）和 `a00 T=5`（row0，a）；对 input row0 全常量 `-1.5`、row1 lane0=`-0.0`/lane1=`1e20`/lane2=`2.0` 的几何据实匹配。
- **count 绑定为 `u64:1`**（3 个 arg，和 S1 的 ABI 一致）；static8 是 4-arg/`u32:0` 体系，不可混用。`u64:1` 使 count read 得到 1，但 body 不使用 count 控制流；和 S1 字面语义一致。
- **TMA 语义的残余歧义（重要，已向 lead 报告）**：`a00 T` 是 offset vreg 索引；`notes/xmnpu-dense-cvt.md:64` 与 `notes/xmnpu-p2-reduce-gemm-design.md:31,172-187` 记录了真机 PASS 的“uniform vreg 偏移→512 lane 广播”行为，而 `notes/xmnpu-p2-gemm-static.md` §12.5 声称 `a00 T=5` 是读取整行 512-lane 向量。若 T=5 同时用作 uniform 广播，两个解释在 S1b 上结果相同，因为 row0 在所有 lane 上是常数 `-1.5`：`rn(-1.5*B[i])` 与“广播标量 a[0] × B[i]”逐 bit 相同。**因此 S1b 的 expected 在两种语义下都正确，但它不能区分“整行 load”与“标量广播”，也不能单独验证 kc-elem §12.5 的 elementwise 修复。** 这不否定 S1b 作为几何对照的价值，但报告/窗口结论必须保留该限制。

### 3.2 独立预期值复核

- 独立参考（不 import 作者 expected 生成器，直接读 input）：
  ```python
  x = np.fromfile(input, dtype='<f4').reshape(8, 512)
  prod = (x[0].astype(np.float32) * x[1].astype(np.float32)).astype(np.float32)
  y = (np.float32(0.0) + prod).astype(np.float32)
  ```
- 结果：`y` 的 2048 B 与 `gemm_static_s1b.expected.bin` **逐字节相等**；SHA `6d7cef74…`。row0 全部为 `-1.5`（`-1.5*B` 有限，无 NaN/Inf）；`acc=+0.0` 与 IEEE 加法对 `-0.0` lane（`-1.5*-0.0=+0.0`）逐位一致；rows1..7 不使用也不比较。
- 作者旧 `simulate_s` 的“elementwise 当标量广播”问题不影响 S1b：**S1b 自身 expected 已独立核验正确**（见 §12.5/§13 背景）；S1b 不能反向证明旧 S1 expected 是对/错，因为 S1b input 的设计让两种解释同值。

## 4. guard strict 与负例实测

### 4.1 strict 结果（默认 waiver / --no-waiver）

| 对象/状态 | 命令/模式 | 结果 |
|---|---|---|
| S1b ELF 未登记 | `guard.py elf <elf> --no-waiver`（默认同样） | **FAIL** errors=12（`ISA_SYNC_UNVERIFIED`×10、`ISA_CTRL_UNVERIFIED`×2；全部 policy-only）；warnings=0、waived=0、infos=1（CFG 注记） |
| S1b plan 未登记 | `guard.py plan --summary --elf-root <s1b> <plan>` | **FAIL** errors=12（同上，由内嵌未登记 ELF 合并而来）；plan 自身无 hard finding |
| S1b ELF 已登记（进程内模拟） | `validate_elf(strict=True, waiver=True)` | **PASS** errors=0、warnings=2、waived=12（两 code 记录分别 count=10/2） |
| S1b ELF 已登记 | `--no-waiver` | **FAIL** errors=12（预期；policy 缺口不消失） |
| S1b plan 已登记（或仅 ELF 已登记） | 默认 waiver | **PASS** errors=0（waived=12；仅 ELF 登记时 plan 也 PASS，原因见 4.3） |

API 说明：`Report.errors` 是按 code 聚合的 2 条 Finding 记录（count=10/2）；CLI 的 `errors=12` 是逐 finding 计数。二者不矛盾。

### 4.2 逐词/plan 负例（实测，临时目录字节副本，不改仓库）

| 负例 | 结果 |
|---|---|
| word48 MUL→ADD（改 1 个 opcode，SHA 变化后无豁免） | **FAIL** errors=12（policy sync/ctrl 仍暴露；未新增 unknown） |
| word48 替换为未知 opcode `0x900` | **FAIL** errors=13，新增 `ISA_UNKNOWN_OP`×1 |
| word34 marker 换成 `d4c/02` 回边 | **FAIL** errors=11（sync10 + ctrl1；guard 未对 d4c/02 形成额外 CFG 硬错误，但未登记 SHA 仍使 policy 失败） |
| word34 marker 换成有效 NOP | **FAIL** errors=11（sync10 + ctrl1；NOP 被解码以消去一个 ctrl） |
| word8 换成 0（未知编码） | **FAIL** errors=13，含 `ISA_UNKNOWN_OP`×1 |
| policy-clean 变异（10 个 d60 换成已解码 `0xD600010100000000`、2 个 marker 换有效 NOP、word48 改 ADD） | **PASS**（0 个 finding）——guard 不是 allowlist，只靠精确 SHA 豁免 policy 缺口；窗口脚本必须锁 SHA |
| plan A box 4 行 / C box 1 行 / out buf 2048 / inp buf 8192 / count u64:2 / dispatch=2 / traversal=1 / shared=0x10000 | **全部 PASS**（guard 不校验 plan 字节、几何、arg 值与 TMA 绑定；已知缺口） |
| plan 删除 `arg=u64:1` | **FAIL** `ABI_ARG_COUNT_SHORT`×1 |
| plan count 改 `u32:0 u32:0` | **FAIL** `ABI_ARG_COUNT_EXTRA`×1 + `ABI_PARAM_SIZE`×1 |
| plan 引用未知 ELF 文件 | **FAIL** `PLAN_ELF_UNRESOLVED`×1 |
| plan 换 S1 的 ELF+kernel（冻结族） | **FAIL** `PLAN_PL1_DEVICE_FAILED` + `ELF_DEVICE_FAIL_RECORDED` + policy 12（errors=14） |
| plan 换 static8 的 ELF+kernel（仍为 3-arg plan） | **FAIL** `ABI_ARG_COUNT_SHORT`+`ABI_PARAM_SIZE`（errors=2，waived=18） |
| plan 无 node（只剩 buf） | **PASS**（0 findings；guard 不要求 plan 必须有 node） |
| 只登记 plan SHA、不登记 ELF，原 plan + 改 word48 的 ELF | **PASS**（errors=0，warnings=12 waived=12）——**关键缺口**：plan waiver 会把内嵌未登记 ELF 的 policy findings 一并降级；窗口脚本仍须独立 pin ELF SHA |
| 只登记 ELF、不登记 plan，原 plan + 改 word48 的 ELF | **FAIL** errors=12（此时无 plan waiver 掩盖，符合预期） |

- **SHA 精确匹配确认**：`b9c8850e…`、`1d0d0f7d…` 均为完整 64 hex，不在现有 `REVIEWED_P1_ELF_SHA256` / `BASELINE_PLAN_SHA256`，也不与 S1/S2/K2/K4/static8/v5 的任何 SHA 相同；成员检查按完整 SHA，支持 prefix 查询的假设被否定（`S1B_ELF_SHA[:16] in REVIEWED` 为 False）。登记不会按文件名/前缀覆盖其他 ELF。
- **登记模式的直接验证**：
  - ELF-only：`guard elf` PASS、`guard plan` PASS（waived=12）；
  - plan-only：`guard elf` FAIL、`guard plan` PASS（并可使未登记 policy 变异 ELF 的 plan PASS，见上）；
  - ELF+plan：两者 PASS。**建议至少登记 ELF；为了与 §9.48 的登记惯例和 traceability 一致，可同时登记 plan，但必须知悉上表的 plan-waiver 缺口。**

### 4.3 作者的负例覆盖

`tools/test_xmnpu_p2_gemm_static.py` 的 S1b 负例（`test_s1b_negatives`，line 907 起）覆盖：
- 25 个词级变异（NOP/错词/sync 变体/回边/计数更新/append/truncate/insert 等）；
- 13 个 plan 变异（A box=4、C box=1、buffer 4/1 行、u64 变值/缺失、u32、dispatch/shared 变值、错 ELF/kernel、缺/多 node、多 buf 等）；
- 旧族 SHA 冻结与 S1b 语义/合约/产物检查（`test_s1b_structure`、`test_s1b_semantics`、`test_s1b_artifacts`、`test_s1b_contract`）。均通过；作者侧 `s1b_check_plan` 检查比 guard 更严（会拒绝 guard 放过的几何/缺 node）。

## 5. 本地测试证据（实际运行）

```bash
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py   # 558/558 PASS（含 S1b 107 项）
tools/mlvenv/bin/python tools/test_xmnpu_guard.py            # 184/184 PASS
tools/mlvenv/bin/python tools/test_xmnpu_guard_gemm_v5_registry.py # 6/6 PASS
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py        # 65/65 PASS
tools/mlvenv/bin/python tools/xmnpu_guard.py elf artifacts/xmnpu/p2gemm_static/s1b/probe_ProbeGemmOuterStaticK1bF32_b9c8850e50.elf --no-waiver
tools/mlvenv/bin/python tools/xmnpu_guard.py plan --summary --elf-root artifacts/xmnpu/p2gemm_static/s1b artifacts/xmnpu/p2gemm_static/s1b/gemm_static_s1b.xkg
```

- 日志：`/tmp/kcrev_s1b/test_gemm.log`、`test_guard.log`、`test_registry.log`、`test_preflight.log`（一次性离线日志，不入库）。
- 未改 `tools/xmnpu_guard.py`、`notes/xmnpu-guard.md`；本次独立核查只在进程内临时修改 guard 集合（未落盘），负例改的是 `/tmp` 副本。

## 6. 登记建议与给 lead 的精确修改

**Verdict：可登记（离线，device NOT RUN）。** 无 ELF/plan/expected 修订要求；不解除 S1/K2/K4 冻结。

1. 在 `tools/xmnpu_guard.py` 的 `REVIEWED_P1_ELF_SHA256`（`tools/xmnpu_guard.py:679`，static8 条目在 699–700 行）追加精确 SHA（插在 700 行后即可）：
   ```python
   # task-117 S1b: kc-guard3 independent review
   # notes/xmnpu-guard-review-gemm-s1b.md; guard §9.50.  device NOT RUN.
   # S1b = S1 80-word kernel; A/C box 512x8; .bss=0x20000.
   'b9c8850e5060463022b9866e01b52f06fa2c373b452e4d164a6b6ba8b00cc233':
       'artifacts/xmnpu/p2gemm_static/s1b/probe_ProbeGemmOuterStaticK1bF32_b9c8850e50.elf (P-G1-S1b geometry control; words==S1; A/C box 512x8; .bss=0x20000; device NOT RUN; notes/xmnpu-guard-review-gemm-s1b.md, guard §9.50)',
   ```
   `BASELINE_ELF_SHA256` 在 `tools/xmnpu_guard.py:1254` 自动并入 `REVIEWED_P1_ELF_SHA256`，无需另加。
2. 按 §9.48 惯例，可在 `BASELINE_PLAN_SHA256`（`tools/xmnpu_guard.py:1269`，S1/S2/K4/static8 在 1280–1283 行）追加：
   ```python
   '1d0d0f7d5cf87d85408448dda6b69b6f93ca148db7342bdb60cea831ac476ce3',  # gemm static S1b (geometry control; device NOT RUN)
   ```
   **注意**：当前 guard 的 plan waiver 会将内嵌 ELF 的 policy findings 一并降级；若只登记 plan、不登记 ELF，则 plan 可掩蔽未登记 policy 变异 ELF。因此**必须同时登记上述 ELF SHA**，窗口脚本仍须独立 pin ELF/plan/input/expected SHA。若 lead 希望更保守，可只登记 ELF SHA——`guard plan` 仍会因 ELF findings 已 waived 而 PASS；但按现有约定建议两处都登记并记录限制。
3. 更新 `tools/test_xmnpu_guard_gemm_v5_registry.py`：现有 `GemmV5RegistryTest` 只有 S1/K2/K4 frozen、static8 pass、loop8 fail 等 6 项。登记后新增 S1b 条目到独立的 `S1B_ELFS`/`S1B_PLANS` 并纳入检查；至少断言：
   - S1b ELF/plan strict PASS（errors=0，waived=12）；
   - `--no-waiver` 对 S1b ELF 仍 FAIL errors=12；
   - S1/K2/K4 仍 fail-closed、static8 仍 PASS（防止登记回归）；
   - loop8 仍不登记；plan 几何篡改的 guard 已知缺口不要误写成“guard 会拒绝”（断言应记录 guard 现状）。
   当前 `tools/test_xmnpu_guard.py` 没有按 `REVIEWED_P1_ELF_SHA256` 集合长度/总 waived 计数的断言（具体 corpus 的 27/15/14/6/8/2、waived 33/11/13 等计数不变）；无需改计数，但登记后应复跑 184 项。
4. `notes/xmnpu-guard.md` 建议新增 **§9.50**（lead 统一落盘），要点：
   - 审查报告 path/sha256；S1b ELF/plan SHA；未登记 strict FAIL errors=12（policy-only）；登记后 strict PASS（waived=12）；`--no-waiver` 仍 FAIL；device NOT RUN。
   - 语义依据：S1b 80 词与 S1 逐词相同、A/C box 512×8、buffer 8 行、input row0 常量使 row0 输出在两种 a00 T 语义下相同；只比较 row0，rows1..7 未定义；`.dsmem` 符号缺失同 S1（非根因）；word8 count read 保留。
   - 限制/风险：guard 不校验 plan 几何/arg、plan waiver 可掩蔽未登记 ELF policy、policy-clean 变异可过；窗口脚本必须 pin SHA；S1/K2/K4 冻结继续；不许把 S1b 当作已验证基线。
5. 窗口前：先 `tools/xmnpu_guard.py ...` 复核；再 `tools/xmnpu_p2_gemm_static_device.py --check --variant s1b`，确认 S1b 门禁 PASS（默认 `--check` 因 S1/K2/K4 frozen 仍会整体 fail-closed，属预期）；由 lead 批准后单次、持锁、`timeout 30`、前后健康检查；只比较 `out[0:2048]`，rows1..7 丢弃。

## 7. 残余风险与待决项

1. **TMA `a00 T` 语义歧义**：`notes/xmnpu-p2-reduce-gemm-design.md:31,172-187` 的 uniform vreg 真机 PASS 记录支持“广播”解释，而 §12.5 主张“整行向量 load”。S1b expected 在两种定义下同值，故 S1b PASS 不能裁决该争议；若要验证真实 elementwise 修复，仍需非恒定 row0 的后续探针（且需先解决语义定义）。
2. `.dsmem` 符号缺失：S1b 与 S1 相同；若 S1b 真机仍 FAIL，优先制作补 `.dsmem` 符号的 S1c（保持其余不变）。
3. word8 count read 保留且不用于控制：与 S1/P-G1 相同；若几何修正后仍 FAIL，再考虑去掉 count read 的 S1d。
4. C TMA store 写 output rows1..7（未定义）；下游/窗口比较不得读取；`meta.contract` 已声明。
5. guard 自身已知缺口：plan 几何/arg/TMA 不校验、无 node plan 可过、plan waiver 掩蔽未登记 ELF policy、policy-clean 类变异可过、`--no-waiver` 是唯一硬门；窗口脚本 pins 是必需防线。
6. `meta.json` 的 `elf_sha256=null`：可选清理（现有 `sha256` 正确且脚本使用它）；不影响登记。
7. S1b 未上真机；S1b 真机 PASS 只支持“几何/搬运假设”而非完整证明 S1 的根因；S1/K2/K4 继续 frozen，不因 S1b 登记而复跑。

## 8. 最终建议（一句话）

**S1b（ELF `b9c8850e…`、plan `1d0d0f7d…`）可登记为 `device NOT RUN` 离线候选**：至少将 ELF SHA 加入 `REVIEWED_P1_ELF_SHA256`，按既有约定可把 plan SHA 加入 `BASELINE_PLAN_SHA256`；在 lead 批准与窗口脚本 pin 之前不得上真机、不得宣称已验证；S1/K2/K4 冻结状态不变。
