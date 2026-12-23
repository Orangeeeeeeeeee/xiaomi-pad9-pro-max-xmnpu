# xmnpu-guard 审查：P-G1-S1i（8 行独立数据/地址静态探针）

- 审查：kc-guard3（独立复核） / 2026-12-24；纯离线，不触 adb/设备。
- 对象：`artifacts/xmnpu/p2gemm_static/s1i/`，176 words / ELF 3264 B；生成器
  `tools/xmnpu_p2_gemm_static.py`（S1i 定义/发射）；guard
  `tools/xmnpu_guard.py`；测试 `tools/test_xmnpu_guard.py`、
  `tools/test_xmnpu_p2_gemm_static.py`、
  `tools/test_xmnpu_p2_gemm_static_device.py`；笔记
  `notes/xmnpu-p2-gemm-static.md` §18。
- 结论：**离线可登记（已登记）；device NOT RUN**。当前 `--check --variant s1i`
  为 PASS（仅表示静态/本地守门通过，不代表真机 PASS）。无离线阻断；真机仅建议
  lead 批准的**单窗 s1i**，失败即冻结、不重试。残余的 device-only 风险见 §6。

## 1. 产物与 SHA（重算 + SHA256SUMS）

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `probe_ProbeGemmStaticS1i8RowIndependentF32_69dc52d420.elf` | 3264 | `69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515` |
| `gemm_static_s1i.xkg` | 500 | `cba8309f90cedbe647b5c1f831f4830308d408f47851e30a9d92cd6e0e1b28aa` |
| `gemm_static_s1i.input.bin` | 16384 | `c2ecafa38dd459103b0d0b10faf29391010c5ccbc32880e83f803eaac3ca81ff` |
| `gemm_static_s1i.expected.bin` | 16384 | `ff0d658117e6f77e4377a37f4ebd8163ba0325e9ec0b80ae63c9711fc127fb0e` |
| `meta.json` | 14425 | `d45ac5f7fff41b8f1dd4cb99ffa08721b70657007027304d4aaaacc577289a36` |
| `SHA256SUMS` | 473 | `64a42749bf3174056b0027415c8d5c004f72ccbd8493252cf688e63bc24d0dae` |

`cd artifacts/xmnpu/p2gemm_static/s1i && sha256sum -c SHA256SUMS` 全部 OK（5/5）。

## 2. ELF 词表与危险面

- 文件 3264 B；`.k_text` 1408 B / 176 words；`.bss` 0x20000；ABI
  `1c0b00012026000018000000`（sreg=28, vreg=11, dsmem_units=128,
  control=0x2620, mode=0x18）；info `...07`；k_arg
  `0003020304020502`（4 参数：2×TMA u64、2×u32:0）；kernel
  `ProbeGemmStaticS1i8RowIndependentF32`。`.dsmem` 符号存在。
- 词表布局（0-based，含 176 词）：
  - `0..34`：stock unaryABSFloat 前缀 + A_SETUP（word8 保留 stock `d44/02`）；
  - `35..44`：init（相对 S1d/S1h 仅 **word37** 从 `v4=0x800` 改为 `v4=0`）；
  - `45..51`：row0 数据体（2×a00 T=4/5 + MUL/ADD + a20 T=8）；
  - `52..142`：7 个独立的 13 词 row 组（每行 2×a00、2×d60、a20 等）；
  - `143..145`：tail sync7/sync3/d4c/06；`146..149`：stock cleanup（word149
    stock d44）；`150..173`：stock C_SETUP；`174` EXIT；`175` NOP。
- 与 S1h/S1d/static8/stock 的逐词 diff 与 §18.4 相符：S1i 是在 S1d/S1h
  数据体的 row0 上扩展 7 个独立行组；没有 count read/update、没有新增
  `d02/13`（0xC004）、没有 `d4c/02` 回边、没有 `d54/02`、没有未知 opcode。
  控制字：d44 @8（target word32）、d44 @149（target word174）；
  d4c/06 @34、@145，均为前向，无循环。d60 共 24 个，全部是 corpus 已知
  但未设备验证的变体（`ISA_SYNC_UNVERIFIED`，policy-only；无
  `ISA_SYNC_UNKNOWN_VARIANT`）。
- 安全面：16×a00（8 行各 2 个 load）与 8×a20（8 行各 1 个 store），没有
  `c` 版那种只写回 row0 的问题；`a00`/`a20` 的 8 行 box、A/C buffer 16384
  与 512×8 几何一致。不存在越界/别名/负 offset 的静态迹象；`.bss` 未作为
  未初始化读来源（输入由 plan buffer 给出，输出 8 行写回）。
- 说明：§18.4 写“word8 d44 不做 control 使用”不准确；它是 stock 的
  前向 early-exit guard（非循环控制）。不影响探针安全性，建议原作者后续
  修正措辞（本次按约束未改 §18）。

## 3. 独立 expected 与 compare 复核

不导入作者测试的期望生成器，独立用 NumPy 按 f32 计算：

```
y[r,i] = f32(0.0) + f32(x[r,i] * x[r,0])   # r=0..7, i=0..511
```

- 输入 16384 B（8×512 f32），期望 16384 B（8×512 f32）；
  `max_abs(ref - expected) = 0.0`，全部有限；8 行输出互不相同；row0 不是
  常量；`expected` row0 sha256 =
  `d4946385c92438f9b9d09e9546d0a4864a5a3602fe8c97864dd1b0096eeff3b9`。
- 与 S1d/S1h 的 row0 期望 `6d7cef74…` 不同（因 word37=0 与 seed
  20261226），不得复用旧 expected/只比 row0。meta 的
  geometry/compare 明确写 `computed_output_rows=compared_output_rows=0..7`，
  `undefined_output_rows=[]`；plan 的 box=512×8、buffers=16384 与之一致。

## 4. guard 审查与登记

- 登记前独立运行（`--no-waiver` 同值）：ELF 与 plan 均
  `errors=26 warnings=0 infos=1/0`，全部 policy-only：
  - 2× `ISA_CTRL_UNVERIFIED`（d4c/06 at 0x110）；
  - 24× `ISA_SYNC_UNVERIFIED`（24 个 d60 变体；首条示例
    b4=2/b5l=1，聚合显示）。
  无 HARD 类 finding（无未知 opcode/非法控制流/ABI/参数/描述符错误）。
- 已登记到：
  - `tools/xmnpu_guard.py:812` `REVIEWED_P1_ELF_SHA256`，S1i ELF
    `69dc52d4…`；
  - `tools/xmnpu_guard.py:1427` `BASELINE_PLAN_SHA256`，S1i plan
    `cba8309f…`；
  - 注释为 device NOT RUN；guard 笔记 §9.61 引用本文件。
- 已新增 S1i 专属模板契约与不可 waiver 的 plan 检查：
  - `TEMPLATE_CONTRACTS["gemm_probe_static_s1i_f32"]`
    （`tools/xmnpu_guard.py:4279`）、精确 SHA 映射（`:4362`）、常量/
    `_s1i_expected_words`/`_tp_check_gemm_s1i`（`:6902` 起）；
  - `_s1i_plan_node_check`（`:9609`）与 4-arg/2×TMA/2×u32:0/buffer
    16384/launch 512,1,1/1,1,1/traversal=0/shared=0x20000 硬检查；
  - `PLAN_GEMM_STATIC_S1I_ARGS/TMA/U32/BUFFER/LAUNCH/SHA` 已加入
    `NONWAIVABLE_CODES`（`:1619`），plan-SHA waiver 不能把它们降级为
    warning。
- 登记后结果：
  - `validate_elf` strict PASS（errors=0，waived=26）；
  - `--no-waiver` 仍 FAIL 26（符合静止策略，不掩盖 policy 项）；
  - `validate_template_elf` PASS（176 词精确），`waiver=False` 仍 26
    policy errors；
  - `validate_plan` strict PASS（waived=26）；plan `--no-waiver` FAIL 26；
  - `tools/xmnpu_p2_gemm_static_device.py --check --variant s1i`：
    `LOCAL CHECK PASS`，无 adb 调用；PIN 的 ELF/plan/input/expected/meta
    SHA 全部吻合。
- 回归（最终一轮）：`test_xmnpu_guard.py` **188/188**（184 + 4 个 S1i
  类测试；其中包含新加负例）、`test_xmnpu_p2_gemm_static.py` **1145/1145**、
  `test_xmnpu_p2_gemm_static_device.py` **74/74**、
  `test_xmnpu_preflight.py` **65/65**、
  `test_xmnpu_guard_gemm_v5_registry.py` **7/7**，全部 PASS。
- 注意：`notes/xmnpu-p2-gemm-static.md` §18.5 仍记录旧的 184/“未改 guard”；
  本次按任务约束未改 §18，guard 以本审查和 §9.61 为准。

## 5. 负例与 fail-closed 覆盖

新增 `TestGemmStaticS1iPolicy`（`tools/test_xmnpu_guard.py:6616`）覆盖：

- 词级负例：word8（d44 改坏）、word37（v4 非 0）、word35、word52、word63
  （MUL→ADD）、word145、word149、word174（EXIT 改坏）、长度非 176、
  metadata `arg`/kernel 名变化 → 模板检查 FAIL 或对应硬门；
- 旧 SHA 不继承：static8/S1h/S1d 旧 SHA 不映射到 S1i contract；旧
  `d44`/参数语义不被误放；
- plan 负例：合成 plan SHA、短/多 args、A box 4 行、u32:1、buffer 8192、
  block 256、shared 0x10000 → 对应 `PLAN_GEMM_STATIC_S1I_*` 硬错误；
  正常 S1i plan 通过。
- 运行测试已验证 `TEMPLATE_*` 与 `PLAN_GEMM_STATIC_S1I_*` 不可 waiver；
  旧 variant 的冻结表未动。
- 残余（非本次引入的通用机制）：plan 只以 plan SHA 门控 ELF waiver；设备
  脚本必须继续独立 pin 全部 5 个 SHA。S1i device 脚本已 pin 并在 `--check`
  中核对。

## 6. 残余风险 / device-only 判读

1. **未上真机**：guard 登记/`--check` PASS 仅为离线静态结论；S1d 单组 PASS、
   S1h 8×a20 PASS、static8 静态 8 行 PASS，但 S1i 首次把“8 行×完整独立
   data/sync”组合在一起，仍需真机窗口验证。
2. **24 个 d60 变体均为未设备验证模式**（policy-only，已由 S1i 登记
   waiver）；2 个 d4c/06 同样未解码。这是本轮最大的 device-only 风险；若
   失败，优先排查 sync/流水顺序及 8 行 load wait。
3. **TMA T 语义**：row0 依赖 `v4/v5` 的 T=4/5 以 0x800 为偏移取行；数据体
   语义按 S1d/S1h 已验证语义设计，但“8 行全部独立”仍属 device-only。
   word37=0 已把 row0 改为 `A[0,:]*A[0,0]`；不要与 S1h 的
   `6d7cef74…` 混用。
4. 潜在文档问题：§18.4 对 word8 d44 的“不做 control 使用”措辞不准确；
   §18.5 仍写 keep guard 未改/测试 184。均不阻断登记。
5. `validate_template_policy_elf` 未加入 S1i contract（当前只支持 TileIR
   两 contract）；S1i 的实际守门由精确 SHA + plan 硬门 +
   `validate_template_elf` 承担。若后续统一模板 policy，需要补充此路径。

## 7. 真机窗口建议与判读（由 lead 批准后才可执行）

- 顺序：**仅 s1i 一个窗口**；不得与其他未批准 variant 混在同一轮。不要
  自动重试/切 variant。旧 S1/S1b/S1c_b/S1c_c/S1f 等冻结项继续拒绝。
- 前置：`tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py
  --check --variant s1i` 返回 rc=0；所有 pin 一致；持设备锁、单次
  `timeout 30`、健康前后检查、cleanup、attempts=1、retry=false。
- 成功判读：runner rc=0；输出 16384 B，SHA 等于
  `ff0d658117e6f77e4377a37f4ebd8163ba0325e9ec0b80ae63c9711fc127fb0e`；
  health before/after OK、cleanup OK、attempts=1。
- 失败判读：任何非零 rc、输出 SHA 不符/长度不符、健康或 cleanup 失败均
  视为 FAIL：立即冻结 S1i ELF/plan SHA 到 DEVICE_FAILED，保留 evidence，
  不重试、不改参数重跑；由 lead/作者复盘 sync/TMA 组合。
- 结论：**离线 go（可登记，已登记），真机 go 仅限上述单一窗口**；若需在
  guard 侧再收紧，已由 `PLAN_GEMM_STATIC_S1I_*` 和精确 SHA 覆盖。

## 8. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_guard.py elf \
  artifacts/xmnpu/p2gemm_static/s1i/probe_ProbeGemmStaticS1i8RowIndependentF32_69dc52d420.elf \
  --summary --no-waiver
tools/mlvenv/bin/python tools/xmnpu_guard.py plan \
  artifacts/xmnpu/p2gemm_static/s1i/gemm_static_s1i.xkg \
  --elf-root artifacts/xmnpu/p2gemm_static/s1i --summary --no-waiver
tools/mlvenv/bin/python tools/xmnpu_p2_gemm_static_device.py --check --variant s1i
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py
tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static_device.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_guard_gemm_v5_registry.py
cd artifacts/xmnpu/p2gemm_static/s1i && sha256sum -c SHA256SUMS
```

审查未触 adb/设备；未改生成器、artifact、notes/xmnpu-p2-gemm-static.md §18；
未 commit。
