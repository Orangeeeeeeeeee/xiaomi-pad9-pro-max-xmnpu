# P-G1-AB1b（M=8,K=7,N=512）独立安全审查与登记

- 审查者：kc-guard3；日期：2026-12-24；状态：离线审查完成，**未触 adb / 设备 / runner / 远端**，未 commit。
- 任务：Team task-7 `AB1b guard 独立复核与登记（576 词、74 policy 错误）`（tree `tree-324faf09e84f7871`）。
- 审查对象：`artifacts/xmnpu/p2gemm_static/ab1b/`；作者笔记 `notes/xmnpu-p2-gemm-ab1b.md`；生成器/测试/runner 只读。
- 写范围：`tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、`notes/xmnpu-guard.md`、本文件。未改 AB1b 生成器/测试/产物/作者笔记，未改冻结表，未改旧 SHA/旧 plan。

## 0. 结论

**AB1b 通过本审查，可以登记为 device NOT RUN；本次已登记。** 未发现离线阻断（no HARD / no 新未验证同步或控制形式 / no plan-meta 绑定错）。

- ELF strict（登记后）：`PASS (errors=0 warnings=74 infos=1 waived=74)`；`--no-waiver`：仍 `FAIL errors=74`。
- plan strict（登记后）：`PASS (errors=0 warnings=0 infos=0 waived=74)`；`--no-waiver`：仍 `FAIL errors=74`。
- 模板：`gemm_probe_ab1b_f32` 精确 SHA 映射；结构检查通过；policy 仍 74 个（未把新形式标为 verified）。
- 真机前置：尚无 AB1b 设备窗口；只建议 lead 另批**单一** `ab1b` 窗口，使用只读 `tools/xmnpu_p2_gemm_ab1b_run.py`（`--check` 已 PASS）。失败即冻结、不重试、不切换变体。

## 1. 产物 SHA（独立校核）

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `probe_ProbeGemmAb1bM8K7N512F32_6ee0522ecf.elf` | 6256 | `6ee0522ecf93c92ab61fedfb5a4414cadc5d93f2c4ccf9dbeb51d5958f038115` |
| `gemm_ab1b_m8k7n512.xkg` | 520 | `32f90eb3312097e0157f8f7edf4c694cfbb4a89effd08e9c2d2d766d6a7a9135` |
| `gemm_ab1b_m8k7n512.input.bin` | 16384 | `3a373d1556420e57632a246ac4a1bcf205b98f83a1a137e5bb3996d7e50af8de` |
| `gemm_ab1b_m8k7n512.expected.bin` | 16384 | `2d33285ca8dad5f53beb4c990879bf5eee4283efe792efeb88e9dc4e25d3f565` |
| `meta.json` | 47385 | `7cfb50f16f734320dbcd6ce103e0b285cd19ac4a1f26af53cbc28f90c376efd4` |
| `SHA256SUMS` | 470 | `042d761885d493ca79c5b2676c8cd2b5245a0f4ea57c7d32c8807b6506296834` |

`sha256sum -c SHA256SUMS` 5/5 OK。ELF：1 kernel `ProbeGemmAb1bM8K7N512F32`，`.k_text` 576 词 / 4608 B，`.bss` 0x20000；ABI `1c0b00012026000018000000`（sreg=28,vreg=11,dsmem=128）, info word2=7，`k_arg` `0003020304020502`（4 参数：2 TMA + 2×u32:0），dsmem 符号存在（131072 B）。plan 为 3 条注释 + 1×`buf a`/1×`buf c`（各 16384 zero）+ 1 节点；args 精确为 `arg=tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1 arg=tma:c:3:1:... arg=u32:0 arg=u32:0`，`block=512 dispatch=1 traversal=0 shared=0x20000`；无 `tma:b`/u64。

## 2. 逐词与 A 预打包布局

独立解析器（`/tmp/kcrev_ab1b/verify.py`，未入库；未导入作者 expected 生成器）从 stock unary 前缀、初始化 10 词、8 个 61 词行组、尾 7 词、C_SETUP 24 词重建 576 词，与 ELF 逐词相等。

- 布局：`0..34` stock 前缀（含 word8 `d44`，低 0x17，前向 target 32）；`35..44` init（word37 `D02FAF1300000800`，v4=0x800，v9=0）；`45..532` 8×61 行组；`533..535` sync7/sync3/`d4c/06` marker；`536..539` stock cleanup（含 `d44` 539，低 0x18，前向 target 564）；`540..563` stock C_SETUP；`564` EXIT；`565..575` NOP。
- 行组 m（基址 `45+61m`）：7 个 K 块，每块 `a00 T=4`（B[k,:]，`0x800*k`）+ `a00 T=9`（A uniform，`0x3800+4*(8k+m)`）+ `sync4 low=0` + MUL + ADD；随后 `a20 T=8`（C[m,:]）+ `sync4 low=0x7000`。8 行均写 C，无未写行。
- opcode 计数（独立）：`0x702×143, 0x602×181, 0xa00×112 (56 T4 + 56 T9), 0xa20×8, 0xd00×12, 0xd44×2, 0xd4c×2, 0xd60×72, 0xf00×1, 0xf10×1`；无 `d02`/count/回边、无 `d4c/02`、无 `d54`、无 `d00/06`。`a00` 位置 51+8k/52+8k（m=0..7），`a20` 位置 `104+61m`。
- AB1b 与 AB1a 的差异是 8 行（每行 7 个 B/A 对）与 row7 A 打包 `0x3800+4*(8k+m)`；T=4/T=9 数据词复用 AB1a/rowparam 已验证形式；无 B descriptor、无 T=5。
- 控制流：仅 stock 前向 `d44`（word8→word32、word539→word564）；`d4c/06` 为 34/535 两个 marker；无回跳、无循环、无未知控制变体。

## 3. 独立 expected / 比较范围

公式（作者 meta 与独立脚本一致）：对 m=0..7、i=0..511：
`acc=+0.0f; for k=0..6: prod=rn(A[m,k]*B[k,i]); acc=rn(acc+prod); out[m,i]=acc`（每乘、每加各一次 f32 舍入，无 FMA、无 BLAS 累加）。
- 独立 NumPy 逐字节比较 `expected.bin`：16384 B 全 8 行，`max_abs=0`，全部有限；row4/row5 全 +0，其余行各有 512 个唯一值。
- input 为 8×512 f32、seed 20261229；rows0..6 的 B 行与 row7 A（0x3800 起 k-major 56 f32，余零）符合 meta；无 NaN/Inf 输入。
- compare：`rows=[0..7]`、`bytes=16384`、`valid_output_bytes=16384`、`undefined_output_rows=[]`；不是 AB0/S1d/S1h 的 6144/2048 截断。
- C box 512×8，8 个 a20 store 均带 store wait；A/C buffer 各 16384，与 box 4 行几何一致。

## 4. Guard 登记与 74 errors 处理

已登记（行号为本轮修改后）：
- `REVIEWED_P1_ELF_SHA256`：`tools/xmnpu_guard.py:836`（注释在 `:829-835`）；`BASELINE_PLAN_SHA256`：`:1466`。未加入 DEVICE_FAILED / FROZEN。
- 模板 `gemm_probe_ab1b_f32`：`:4407-4429`；精确 SHA 映射：`:4507-4508`；`TEMPLATE_CONTRACTS`/`TEMPLATE_ELF_CONTRACTS` 生效。
- 常量/词表：`:7444` 起（`AB1B_WORDS=576`、`AB1B_COMPARE_BYTES=16384`、行/T4/T9/A00/A20 位置）；`_ab1b_expected_words()` `:7470`；`_tp_check_gemm_ab1b()` `:7526`；`validate_template_elf` 分发 `:8674`。
- plan 硬门：`_ab1b_plan_node_check()` `:10563`；`validate_plan` hook `:11525`；`PLAN_GEMM_AB1B_ARGS/TMA/U32/BUFFER/LAUNCH/SHA` 加入 `NONWAIVABLE_CODES` `:1686-1692`。
- 新测试 `TestGemmStaticAb1bPolicy`：`tools/test_xmnpu_guard.py:7190-7396`（4 用例）；覆盖登记状态、词表负例、旧变体不可复用、plan 负例（含 `arg=u64:1` 由 U32 检查报错）。

登记前/后的 strict 差异：登记前 ELF/plan 均 `FAIL errors=74 warnings=0 waived=0`（未登记）；登记后 ELF `PASS warnings=74 waived=74`，plan `PASS warnings=0 waived=74`；`--no-waiver` 两者均仍 `FAIL errors=74`。

**74 个错误全部是既有 policy finding，无 HARD、无新形式：**
- `2× ISA_CTRL_UNVERIFIED`：`d4c/06` 在 34、535（AB1b 两个 marker）。
- `72× ISA_SYNC_UNVERIFIED`：`d60` 变体共 6 种：`(b4,reg,low,b5l)=(0,0,0,3)×2`、`(1,0,0,4)×56`、`(1,0,0,7)×2`、`(1,0,0x7000,4)×8`、`(2,0,0,1)×2`、`(2,0,0,3)×2`。
- 独立核对 `SYNC_VARIANT_TABLE`：6 种 `(b4,b5l)` 键均存在且 low 在已知集合内（已知未验证）；`VERIFIED_SYNC` 仍为 `{(0xD60,0x01,0,0,1)}`，未放宽；没有把新 d60 形式标成 verified。无新 waiver。

## 5. 负例与回归

独立 guard 负例（测试内置，实测全 FAIL）：
- 词表：word8 d44 移除、init word37 改写、row0 的 T9 offset 改动、T9→T5、row0/row7 a20 移除、row7 store wait 移除、post marker 移除、cleanup d44 移除、EXIT 移除、注入 count read、截断 575 词、多 1 词、ABI/arg 改字节、kernel 改名——均无法通过模板/结构检查。
- plan：伪造 plan SHA、缺/多 arg、box rows=4、u32 值改动、u64 count、buffer 缩为 8192、launch block 改 256、shared 改 0x10000——均 FAIL，且非 waivable。

回归结果（2026-12-24，离线）：
- `tools/test_xmnpu_guard.py`：`ran=200 failures=0 errors=0` PASS（新增 4 用例）。
- `tools/test_xmnpu_preflight.py`：65/65 PASS。
- `tools/test_xmnpu_p2_gemm_ab1b.py`：342/342 PASS；`tools/xmnpu_p2_gemm_ab1b.py --check`：OK（576 words、16384 B、all 8 rows）。
- `tools/test_xmnpu_p2_gemm_ab1.py`：454/454；`tools/test_xmnpu_p2_gemm_ab.py`：250/250；`tools/test_xmnpu_p2_gemm_static.py`：1145/1145。
- `tools/test_xmnpu_p2_gemm_ab_device.py`：66/66；`tools/test_xmnpu_p2_gemm_ab1_run.py`：8 tests OK；`tools/test_xmnpu_p2_gemm_ab1b_run.py`：9 tests OK。
- `tools/test_xmnpu_p2_gemm_static_device.py`：74/74（既有无 adb 设备脚本单测）。
- `tools/test_xmnpu_guard_gemm_v5_registry.py`：7/7。
- `tools/xmnpu_p2_gemm_ab1b_run.py --check`：`GUARD ... PASS (errors=0 warnings=0 waived=74)` / `AB1b RUN PRECHECK: PASS`；该 runner 仅 `--check`/不触 adb；无 `--skip-guard`。
- 说明：`tools/test_xmnpu_p2_gemm_ab1_device.py` 不存在；实际 AB1 设备测试为 `test_xmnpu_p2_gemm_ab1_run.py`（8 tests）。AB1b runner 单测为 `test_xmnpu_p2_gemm_ab1b_run.py`（9 tests）。

## 6. 残留风险 / 单窗前置

1. **未真机运行 AB1b**。新组合（8 行 × 每行 7 次 T=9 A 窗口 4B uniform + 56 次低 0 sync4 + 8 次 a20 T=8/store wait 0x7000）仍是 device-only；guard 只证明词表/文件/合同与已知 policy finding 的结构一致，不证明 TMA/寄存器/同步执行语义。
2. T=9 为 A 窗口 4B uniform offset 的复用（AB1a 单窗已 PASS），但 AB1b 的 row7 A 打包基址 `0x3800+4*(8k+m)`、8 行重复执行与 K=7 顺序累加是新的组合；需要真机逐字节比较 8 行 16384 B。
3. `d44` word8/539 为 stock 前向 early-exit guard（不是回跳）；`d4c/06` 为 marker；`d60` 的 72 个变体全部已知但未在 AB1b 组合上实测。未发现 `d02/13`、`d4c/02`、`d00/06`、B descriptor、count loop、负 offset 或越界写；C buffer 16384 与 box 8 行匹配。
4. `notes/xmnpu-p2-gemm-ab1b.md` 的作者状态仍写“未登记/guard 196”等审查前信息；按写范围未改。
5. window 前置：lead 批准单窗；运行 `tools/xmnpu_p2_gemm_ab1b_run.py --check`（必须 guard strict PASS，不能 `--skip-guard`），确认 pin ELF/plan/input/expected/meta/SHA256SUMS；单次、持锁、timeout 30、health_before/after、boot_id 不变、清理证据、失败即冻结 AB1b ELF/plan 与证据、不重试、不切换变体；compare 必须 `out[0:16384]` 全 8 行，不得截断到 6144/2048。
6. `validate_template_policy_elf` 仍仅走既有 TileIR 分支（S1i/AB0/AB1a/AB1b 同名残余）；AB1b 由精确 SHA 映射、`validate_template_elf` 与 plan 硬门守门；不改变旧 policy/waiver 行为。

## 7. 修改文件

- `tools/xmnpu_guard.py`：S1b? 不；本轮新增 AB1b 条目/模板/词表/plan 硬门（见 §4），未改旧条目。
- `tools/test_xmnpu_guard.py`：新增 `TestGemmStaticAb1bPolicy` 4 用例（`:7190-7396`）。
- `notes/xmnpu-guard.md`：追加 §9.64。
- `notes/xmnpu-guard-review-gemm-ab1b.md`：本文件。
- 未触 adb/设备/runner；无 commit。

## 8. 真机单窗结果（2026-12-24，lead）

- guard 登记后 lead 另建 AB1b 专用 runner `tools/xmnpu_p2_gemm_ab1b_run.py`
  （测试 `tools/test_xmnpu_p2_gemm_ab1b_run.py` 9/9，`--check` 为
  `GUARD ... PASS (waived=74)` / `AB1b RUN PRECHECK: PASS`），并执行唯一单窗。
- 窗口结果 **PASS**（2026-12-24 07:13:24）：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_ab1b_20261224_071324/`；out 16384 B、
  out sha `2d33285ca8dad5f53beb4c990879bf5eee4283efe792efeb88e9dc4e25d3f565`
  == expected，全 8 行逐字节比较；attempts=1、retry=false、variant_switch=false；
  runner rc=0/adb_rc=0、0.118 s；health 前后 ok、boot_id `26dedf3e…` 未变、
  uid=0、cleanup rc=0；无 FROZEN。
- 本节仅回填真机,不改变 §1–§7 的独立复核结论与 guard 表项；74 条既有 waiver
  原样保留，`--no-waiver` 仍 FAIL 74，未新增已验证同步形式。真机 PASS 关闭
  §6.1 的单窗前置，但预打包静态探针不等于通用 GEMM/Gate M2。
