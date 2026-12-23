# xmnpu-guard 审查：P-G1-AB1a A 窗口 4B uniform 广播静态探针（离线审查 + 真机回填）

- 审查：kc-guard3（独立复核）/ 2026-12-24；Team task-5 `ab1a-review`，tree `a5b0ac6746790632`。
- 对象：`artifacts/xmnpu/p2gemm_static/ab1/`，192 words / ELF 3184 B；
  生成器 `tools/xmnpu_p2_gemm_ab1.py`；测试 `tools/test_xmnpu_p2_gemm_ab1.py`；
  作者笔记 `notes/xmnpu-p2-gemm-ab1.md`（278 行）。
- 结论：**离线审查通过，已按精确 SHA 登记；离线审查时 device NOT RUN，后续真机单窗 PASS（§9）。** 26 类
  strict error 已逐项复核，均为已知 policy-only 形式，没有新增 ISA/同步变体，
  未放宽 `VERIFIED_SYNC` 或旧 waiver。T=9 的 4B uniform offset 在 **A 窗口**
  与 2 描述符/4 参数、8 行 C box 的组合仍是 **device-only 新风险**；只允许
  lead 另行批准的单一 AB1a 窗口，失败即冻结、不重试。
- 说明：审查时作者笔记 §7 的 26 errors 与本次独立复算一致；lead 消息中的
  “19 errors”是 AB0 的旧数字，AB1a 实际为 **26**（2×`d4c/06` + 24×`d60`）。
  `notes/xmnpu-p2-gemm-ab1.md` 的 `meta.contract.guard` 与 guard 192/192 数字
  是本任务前的作者状态，按写范围未改作者笔记；以本审查记录为准。

## 1. 产物与 SHA（独立重算）

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `probe_ProbeGemmAb1aM8K1N512F32_85a8761e4e.elf` | 3184 | `85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355` |
| `gemm_ab1a_m8k1n512.xkg` | 511 | `af07251ac636c0af3e2f62cc7d0356cdae748a9b35fc3e14b1462ce4b6cf3e45` |
| `gemm_ab1a_m8k1n512.input.bin` | 16384 | `be6462bb1c7ba490ee21b943ccac5a2621c85df49ec7c4496129ab5eeaef1192` |
| `gemm_ab1a_m8k1n512.expected.bin` | 16384 | `086e88862911a91bb6650878faecc4250eec0807a54f0139bebe98ab0a9f8c9f` |
| `meta.json` | 25692 | `f51619766d1943c2e985250723059ad7c68cc6cb3cccca13b8ea69a950f92638` |
| `SHA256SUMS` | 470 | `2b9b8978a827592d7fb11c559e23dab436810e04d6f400e987b36d61960de7f3` |

`cd artifacts/xmnpu/p2gemm_static/ab1 && sha256sum -c SHA256SUMS`：5/5 OK。
`meta.json` 中 `device_verified=false`；ELF 3184 B，`.k_text` 1536 B（192 词），
`.bss` 0x20000；ABI `1c0b00012026000018000000`（sreg=28，vreg=11，
dsmem_units=128），info word2=7，k_arg `0003020304020502`（4 参数），
kernel `ProbeGemmAb1aM8K1N512F32`，module `probe_p2_gemm_ab1a.mida`；
`.dsmem` 符号存在。

## 2. 逐词布局与 A 预打包

192 词（0-based）：

- `0..34`：stock 4 参数前缀 + A_SETUP；word8 为 stock
  `d44/02`（前向 target word32）；marker 34。
- `35..44`：init；**word37=0**（`movi_v v4=0`），即每行 row group 内重新
  建立 v4/v9/v8，而不是沿用 A 窗口基址。
- `45..148`：8 行 × 13 词行组（m=0..7），每行：
  - `movi v4=0`（B 窗口基址）/ `movi v9=0x800+4*m`（A 窗口 row1 的
    A 标量，4B uniform offset）/ `movi v8=0x10000+0x800*m`（C 行基址）；
  - 2×`a00` T=4（B）与 T=9（A 标量），sync low=0，MUL、ADD；
  - 1×`a20` T=8 写 C 行，sync low=0x7000（store wait），`movi v1=0`。
- `149..151`：sync7、sync3、`d4c/06`；`152..155`：stock cleanup（word155
  stock `d44`，前向 target word180）；`156..179`：stock C_SETUP；
  `180`：EXIT；`181..191`：11×NOP。

独立扫描结果：

- 16×`a00`：`50,51,63,64,76,77,89,90,102,103,115,116,128,129,141,142`；
  T=4 在 `50,63,76,89,102,115,128,141`；T=9 在
  `51,64,77,90,103,116,129,142`。
- 8×`a20`：`56,69,82,95,108,121,134,147`，全部 T=8；8 个 store wait
  与 8 行 C 一一对应。
- `d44` 仅 `word8`（word32）与 `word155`（word180），均为前向 early-exit；
  `d4c/06` 在 `34,151`；无 `d02`、无 `d54`、无 `d4c/02`、无回边、无循环、
  无 count read/update、无 B descriptor。
- `movi v9`（word51 等）与 rowparam 已设备验证的 T=9 词形完全一致：
  `0x70294f0200000900` 等（2 描述符/4 参数是新的 plan/ABI 组合）。
- A 输入预打包：8×512 f32；row0=B，row1 的前 8 个 f32 为
  A[0..7]=`[1.0,-0.5,0.0,-0.0,2.0,1e-20,-1.5,3.25]`，row2..7 全零；
  row1 的 A[m] 位于 `0x800+4*m`，供每行 T=9 读取。A row2..7 虽被 TMA
  装入但本探针不使用；C 为 512×8 box，8 行全部由 8 个 `a20`/store wait
  写出（无未定义输出行）。

逐词对应：AB1a 与 stock 相同 42 个位置（`0..36`、`86`、`140..143`）；
与 S1i 相同 `0..44`（45 词），60/76 等滚动行组后的位置与 S1i 不同；
与 AB0/rowparam 的关键差异正好是声明的 T=9 A 窗口、2 描述符/4 参数、
8 行 C 写出。没有发现未声明的新 opcode 或新控制流。

## 3. expected / compare 的独立复核

不导入作者生成器/测试的 expected 代码，独立用 NumPy 的 f32 逐 op 计算：

```
B = input_row0                         # 0x000, T=4
A[m] = input_row1[m]                   # 0x800 + 4*m, T=9
y[m,i] = f32(f32(0.0) + f32(A[m] * B[i]))
```

- 8 行 × 512 列全部定义，`compare.bytes=16384`；本次独立复算与
  `gemm_ab1a_m8k1n512.expected.bin` **逐字节相等**（`max_abs=0`），
  16384 B 全比较，不存在 AB0/S1d 的 rows 3..7 未定义窗口。
- 输入 row1 的 A 标量包含 `+0.0/-0.0`、`1e-20`、角点 B 的 `±1e-10`、
  `1e20` 等；参考按 f32 两次舍入，不使用 f64/BLAS 结果替代；全部输出
  有限。row2/row3 对应 A=+0/-0，输出为零的位模式需逐字节核对。
- `meta.json` 的 `input/output_bytes=16384`、`computed/compared rows 0..7`、
  `valid_output_bytes=16384`、`undefined_output_rows=[]` 与 plan/ELF
  一致；A rows loaded unused `[2..7]` 被明确记录，不是未初始化的隐式读。
- 判断：expected 语义与作者笔记 §0/§2/§3 一致，且只比较 8 行全部有效输出；
  **不存在“只比 row0 掩盖 rows1..7”或未定义行被当作通过的问题**。

## 4. guard strict 的 26 errors 处理

登记前（> 未登记；强制 strict/no-waiver 同为 FAIL）：

```
== ELF ... : FAIL (strict=True errors=26 warnings=0 infos=1 waived=0) ==
== PLAN ... : FAIL (strict=True errors=26 warnings=0 infos=0 waived=0) ==
  2× ISA_CTRL_UNVERIFIED  d4c/06 @0x110 (word34,151)
  24× ISA_SYNC_UNVERIFIED @0x70
```

- 24 个 `d60` 变体的 (b4,reg,low,b5l) 为：
  `(0,0,0,3)×2`、`(1,0,0,4)×8`、`(1,0,28672,4)×8`、
  `(1,0,0,7)×2`、`(2,0,0,1)×2`、`(2,0,0,3)×2`。
  这六个形式与 S1i 的 24 个 d60 变体**完全相同**（S1i 已按精确 SHA
  登记，但仍是 known-unverified 的 policy findings）；没有
  `ISA_SYNC_UNKNOWN_VARIANT`，没有新 b4/reg/low/b5l 形式。2 个
  `d4c/06` 也是 S1i/AB0 已有 marker 形态。
- `VERIFIED_SYNC` 未修改；没有给任何新形式加 waiver。登记只把 AB1a
  加入精确 SHA 的 reviewed 集合，使上述 policy findings 成为 waived；
  `--no-waiver` 仍为 errors=26，证明不是用 waiver 掩盖新形式。
- 登记后：
  - ELF: `PASS (strict=True errors=0 warnings=26 waived=26)`；
  - plan: `PASS (strict=True errors=0 warnings=0 waived=26)`；
  - `--no-waiver` 两者仍 FAIL 26。
- 结论：**没有不能证明的 ISA/同步模式；本任务未放宽旧 waiver。**

## 5. plan / meta / 设备门禁复核

- plan 511 B：3 个非注释行（2 buffer + 1 node）；`buf a 16384 zero`、
  `buf c 16384 zero`；节点为
  `arg=tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1`
  `arg=tma:c:3:1:512,8,1:512,8,1,1:512,8,1,1`
  `arg=u32:0 arg=u32:0`；`block=512 dispatch=1 traversal=0 shared=0x20000`。
  无 `u64` count、无 `tma:b`；2 个 TMA descriptor 对应 A/C 两个 512×8 box。
- meta：`template=gemm_probe_ab1a_f32`、kernel/module、abi/info/arg、
  geometry A/C 512×8、input/output 16384、computed/compared rows 0..7、
  `undefined_output_rows=[]`、`device_verified=false`；与 ELF/plan 一致。
  作者 `meta.contract.guard` 仍写“未登记”（见 §1 说明），属审查前状态，
  不改变本次已登记事实。
- 设备门禁状态：**本任务没有 AB1a 专用 device runner/`--run` 脚本**；
  `tools/xmnpu_p2_gemm_ab_run.py` 只认 AB0，不能用于 AB1a。作者笔记
  §8.1 已明确需另建 AB1a 单窗 runner。`tools/xmnpu_p2_gemm_ab1.py --check`
  是作者自检（artifact/meta/plan/expected），不替代 guard strict 门禁。
- `tools/xmnpu_guard.py` 本次登记/契约（当前行号）：
  - `REVIEWED_P1_ELF_SHA256`：`85a8761e…`（`:828-830`）；
  - `BASELINE_PLAN_SHA256`：`af07251a…`（`:1453`）；
  - `PLAN_GEMM_AB1A_ARGS/TMA/U32/BUFFER/LAUNCH/SHA` 纳入
    `NONWAIVABLE_CODES`（`:1664-1669`）；
  - 模板契约 `gemm_probe_ab1a_f32`（`:4363-4392`）与精确 SHA 映射
    （`:4455-4458`）；
  - `AB1A_CONTRACT/KERNEL/ELF_SHA256/PLAN_SHA256/ABI/INFO/ARG/WORDS=192/
    COMPARE_BYTES=16384`（`:7247-7275`）；`_ab1a_expected_words()`
    （`:7275`）精确重建 192 词；`_tp_check_gemm_ab1a()`（`:7326`）
    校验 ABI/info/arg/精确词表/16×a00 位置/8×a20/8 行写回/T=9 偏移；
    `validate_template_elf` 分发（`:8454`）；
  - plan 硬不变量 `_ab1a_plan_node_check()`（`:10225`）：4 args（2 TMA
    + 2×u32:0）、TMA f32 gid 0/1、P1/P2/P3 512×8×1、A/C 不同 buffer 且
    16384、launch 512/1/1、dispatch/grid 1/1/1、traversal=0、shared=0x20000；
    `validate_plan` hook（`:11147-11166`）还精确比对 AB1a plan SHA。
- 未把 AB1a 放入 `DEVICE_FAILED`；旧冻结表（S1/S1b/S1c_b/S1c_c/S1i/
  AB0 等）未改。`validate_template_policy_elf` 仍只走既有 TileIR 分支；
  AB1a 由精确 ELF SHA 映射、`validate_template_elf`、模板契约和 plan 硬门
  守门（与 S1i/AB0 的既有残余一致）。

## 6. 测试与回归证据

| 命令 | 结果 |
|---|---|
| `test_xmnpu_guard.py` | **196/196 PASS**（新增 `TestGemmStaticAb1aPolicy` 4 个用例） |
| `test_xmnpu_preflight.py` | **65/65 PASS** |
| `test_xmnpu_p2_gemm_ab1.py` | **454/454 PASS** |
| `test_xmnpu_p2_gemm_ab.py` | **250/250 PASS** |
| `test_xmnpu_p2_gemm_ab_device.py` | **66/66 PASS** |
| `test_xmnpu_p2_gemm_static.py` | **1145/1145 PASS**（S1i 不回归） |
| `test_xmnpu_p2_gemm_static_device.py` | **74/74 PASS** |
| `test_xmnpu_guard_gemm_v5_registry.py` | **7/7 PASS** |
| `xmnpu_p2_gemm_ab.py --check` | **AB0 GATE: PASS，rc=0**（不 skip guard；无 adb） |
| `xmnpu_p2_gemm_static_device.py --check --variant s1i` | **LOCAL CHECK PASS，rc=0** |
| `xmnpu_p2_gemm_ab1.py --check` | **AB1a CHECK: OK**（作者自检；无 adb） |

- 新增 guard 测试覆盖：精确 ELF/plan 登记；模板契约正例；word8/d44、
  word37、word35、a00 T=4/T=9 位置、a20 8 行写回、marker、cleanup d44、
  EXIT、截断/多词/错误 length、meta/kernel/arg 修改等负例；plan SHA、参数
  个数/顺序、TMA box、u32、buffer、launch block/shared 等负例；S1i/AB0/
  static8/S1h/rowparam 旧 SHA 不可复用；S1c 冻结项不被改写。
- 无 adb/设备/runner/远端调用；未 commit。新增文件仅为审查记录
  `notes/xmnpu-guard-review-gemm-ab1a.md`。本次未改 AB1a 生成器/测试/
  artifacts/作者笔记；`test_xmnpu_p2_gemm_ab_device.py` 仍只检查 AB0，
  不能作为 AB1a 窗口门禁。

## 7. 窗口前置、判读与失败冻结

- 本次只完成离线审查与 guard 登记，**device NOT RUN**。不得把本登记当作
  AB1a 已设备验证。
- AB1a 专用单窗前置（按作者 note §8，独立复核确认均仍不满足/待办）：
  1. **另建 AB1a 专用只读单窗 runner**（AB0 runner 只认 AB0），pins 必须
     包含 AB1a ELF/plan/input/expected/meta/SHA256SUMS（或等价）；
  2. host preflight：AB1a `--check`、guard plan strict `PASS`（PASS 不能
     依赖 `--skip-guard`）、SHA256SUMS/重建/ABI/plan/meta 检查；确认
     登记后的 guard 196/196 与 preflight 65/65；
  3. lead 批准**唯一一次**窗口；`.devlock` flock、单次、timeout 30、执行前
     health/root（boot_id `26dedf3e…` 不变）、证据/清理由窗口脚本负责；
     不并发 NPU；不重试、不切换变体；
  4. 输出必须 16384 B，`out[0:16384]` 与 expected 逐字节比较；8 行全部
     有效，不能沿用 AB0/S1d 的 6144/2048 截断；`device_verified=false`
     不因运行而改写；
  5. 失败立即冻结 AB1a ELF/plan 与证据，离线分析后再决定冻结/修订；
     不得回退到 AB0 runner 或静默换 T=5。
- 首风险/判读（作者 §8.2，审查确认）：
  - T=9 是 **A 窗口**的 4B uniform offset（0x800+4m），rowparam 只在 B
    窗口 3 描述符场景验证过；AB0/S1i 只验证过 T=4/T=5。若 A 标量按错
    lane/行广播，会出现列向缩放/全行相同错误，优先检查该语义。
  - 8 行 C 全部写出是本探针新规模；若某行错误，查 v8 行基址/T=8 store
    wait 对应关系；不能以未定义行解释（`undefined_output_rows=[]`）。
  - 若全 1.0/与输入无关：查 word8 d44、low=0、TMA A_SETUP、ABI/plan；
    不要先怀疑 expected。若 row0 正确其它行错：查 v9 offset 与 A row1
    打包；若 NaN/Inf/低字节不稳：查 f32 两次舍入、输入角点、`+0.0` 加法；
    不重试真机。
- 剩余 device-only 风险：T=9 A 窗口 4B offset、2 描述符/4 参数、
  8×a20 T=8/8 行 store wait、24 d60 变体与 2 d4c/06 在 AB1a 自身组合上
  尚未实测。通过单窗后才可回填风险状态；AB1b/AB2（多 K/3 描述符）不在
  本任务范围。

## 8. 备注与残留

- 作者笔记 §0/§4 写“未登记/guard 192 行”，是审查前状态；本审查已登记，
  guard 测试为 196/196，但按写范围未改 `notes/xmnpu-p2-gemm-ab1.md`。
- `meta.contract.guard` 同样保留审查前“未登记”文本；如需真机窗口脚本，
  runner 应独立 pin SHAs，不依赖该字段。
- `validate_template_policy_elf` 仍仅支持既有 TileIR contract（S1i/AB0
  同名残余）；AB1a 由精确 SHA 映射、模板契约与 plan 硬门守门。未改变旧
  policy/waiver 行为，也未将任何新 d60/ISA 形式标为 verified。

## 9. 真机单窗回填（2026-12-24 06:29:10，lead）

- lead 使用专用只读单窗 runner `tools/xmnpu_p2_gemm_ab1_run.py --run --confirm-window`
  （`--check` 为 `AB1a RUN PRECHECK: PASS`，strict guard errors=0 waived=26；runner
  单测 8/8）。窗口前 preflight 通过，单次执行 attempts=1/no-retry/no-variant-switch。
- 结果 **PASS**：evidence `artifacts/xmnpu/p2gemm_static/evidence_ab1a_20261224_062910/`；
  runner adb_rc=0/rc=0, elapsed 0.104 s；out_bytes=16384、output_size_ok=true；
  `out[0:16384]` sha `086e88862911a91bb6650878faecc4250eec0807a54f0139bebe98ab0a9f8c9f`
  == expected，8 行全部逐字节相等（undefined_rows=[]）。
- health_before/after ok、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、uid=0、
  remote cleanup rc=0；无 FROZEN/无重试。T=9 A 窗口 4B uniform 偏移、2 描述符/4 参数、
  8×a20/std8 行 C store wait 0x7000 的新组合已从 device-only 转为真机 PASS；
  `notes/xmnpu-p2-gemm-ab1.md` §10、`notes/xmnpu-guard.md` §9.63、`notes/xmnpu-toolchain-status.md` §59 已回填。
- 剩余限制：AB1b（K=7）、AB2（3 描述符/更大 K）、24 d60 变体、2 d4c/06 在本组合的
  通用性仍待验证；不改变 S1i/AB0 既有结论；Gate M2 仍未达。
