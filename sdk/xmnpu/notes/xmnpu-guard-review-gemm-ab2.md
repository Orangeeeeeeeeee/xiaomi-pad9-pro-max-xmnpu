# xmnpu-guard 审查：P-G1-AB2a 三描述符 DemoAdd 静态探针（离线）

- 审查：kc-guard3（独立复核）/ 2026-12-24；Team task-9 `AB2a guard 独立复核与登记`，
  tree `tree-46a7761be61f0a5c`。
- 对象：`artifacts/xmnpu/p2gemm_static/ab2/`（6 文件）；生成器
  `tools/xmnpu_p2_gemm_ab2.py`；测试 `tools/test_xmnpu_p2_gemm_ab2.py`；
  device/run 脚本 `tools/xmnpu_p2_gemm_ab2_run.py`（含 host-only `--check`）；
  作者笔记 `notes/xmnpu-p2-gemm-ab2.md`（249 行）。
- 结论：**离线独立复核通过，已按精确 SHA 登记；device NOT RUN。** 11 个 strict error
  实例全部为 policy-only 的既有形式（2×`d4c/06` + 9×`d60`），未发现新 ISA/同步形式；
  未放宽 `VERIFIED_SYNC`、未新增全局 waiver、未改旧冻结表。3 描述符 DemoAdd 前缀 +
  T=9 A 窗口 4B uniform + box1/dispatch=8 + 8 行 C 的**组合**仍是 device-only 风险；
  只建议 lead 另批**单一** AB2a 窗口，失败即冻结、不重试。
- 说明：lead 消息中的“word8 d44”是 stock unary 2 描述符前缀约束，不适用于本
  3 描述符 DemoAdd 前缀；本审查按 lead 决策，不以 word8 d44 作为门，改以
  DemoAdd prefix/suffix 精确切片、d44@12/75、3 描述符 ABI/slots、无 d02/13、
  无 `d4c/02`、无回边/计数循环并辅以 128 词精确契约守门。

## 1. 产物与 SHA（独立重算）

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf` | 2672 | `7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395` |
| `gemm_ab2a_m8k1n512.xkg` | 757 | `ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed` |
| `gemm_ab2a_m8k1n512.input.bin` | 32768 | `3efc6fd9a04c5c7987d8a59c2a8a1109b5e6c01c0414cbc8c64dc726a960a5fd` |
| `gemm_ab2a_m8k1n512.expected.bin` | 16384 | `e751b1614f0e3dd1df206882350a8e7ea1fc938639ceef03b86c369348a081ef` |
| `meta.json` | 30030 | `ca6769d23b9626e276d0f39694d487edc3c8bc90f42d2ea262742b77c5bd49e8` |
| `SHA256SUMS` | 470 | `a91c8cf1d817bc3ead2b7ffbd855d88dff7a0d10b1d043cafb412d85c04ff25a` |

`cd artifacts/xmnpu/p2gemm_static/ab2 && sha256sum -c SHA256SUMS`：5/5 OK。
ELF 2672 B，`.k_text` 128 词（1024 B），`.bss` 0x20000，`dsmem_units=128`;
ABI `201000013026000018000000`（sreg=32，vreg=16，control_raw=0x2630，
mode_raw=0x18），info word2=7，k_arg `000302030403060207020802`（6 参数），
kernel `ProbeGemmAb2aM8K1N512F32`，module `probe_p2_gemm_ab2a.mida`；
`.dsmem` 符号存在。`meta.json` 的 `device_verified=false`；
`compare.rows=[0..7]`，`undefined_rows=[]`，`valid_output_bytes=16384`。

## 2. 逐词布局与独立重建

128 词（0-based）独立重建与 ELF 逐词相等：

- `0..54`：stock DemoAdd 3 描述符前缀原样。**word8 =**
  `0x60209f2000002101`，这是 DemoAdd load-config，**不是** stock unary 的 d44；
  d44 在 **word12**（yn target `0x198`/word51）与 **word75**（target
  `0x320`/word100），均为前向；marker 在 54/71（`d4c/06`）。
- `55..70`：16 词 A 窗口 body。关键序列：word57 `movi_v v9=0`；
  word58 `a00 T=9 reg3`（A[m,0] 4B uniform，shared offset 0）；
  word61 `a00 T=2 reg2`（B 向量）；word62 sync4 low=0；word63 `movi_v v1=0`；
  word64 MUL；word65 ADD；word68 `a20 T=0` 写 C；word69 sync7、word70 sync3。
- `71..114`：stock DemoAdd suffix 整体 +3（marker 71、cleanup 72..75、
  d44@75、C_SETUP 76..98、EXIT 100）。`115..127`：13 个新增 padding NOP
  （stock 尾部 NOP 移位后为 101..114，共 27 个 NOP 101..127）。
- 汇总：markers `54,71`；d44 `12,75`；a00 `58 (T=9),61 (T=2)`；
  a20 `68`；d60 9 个；无 `d02/13`、count read/update、回边、`d4c/02`、
  `d54`、`d00/06` 或 B descriptor。T=4/T=5 不存在。
- Lead 决策（记录）：word8 d44 不是本候选的门；保留 DemoAdd 已验证前缀，
  guard 锁定 d44@12/75、DemoAdd 前后缀切片、3 描述符 ABI/slots，且仍禁用
  d02/13、d4c/02、回边/计数循环。guard 的 128 词精确比较使任何 prefix/suffix
  改动都会失败；此外显式检查 d44 位置、marker 位置、a00/a20 位置、T=9/T=2、
  d02/d54 与 d60 数量。

独立重建的具体序列（与作者表/ELF 一致）：
`55=70201f0200000002`、`56=60200f3300001100`、`57=70209f0200000000`、
`58=a000300004109000`、`59=70202f0200002000`、`60=60202f1400002100`、
`61=a000200004102000`、`62=d600040100000000`、`63=70201f0200000000`、
`64=60202f0000003102`、`65=60201f0100002101`、`66=70202f0200004000`、
`67=60200f3100002100`、`68=a200100004100000`、`69=d600070100000000`、
`70=d600030200000000`。

## 3. input / expected 独立 NumPy 复核

未使用作者测试的 expected 生成器；直接从 `input.bin` 解包：

- input 32768 B = `A` 8×512 f32（16384 B）+ `B` 8×512 f32（16384 B）；
  A 行首 `A[:,0] = [1.0, -0.5, 0.0, -0.0, 2.0, 1e-20, -1.5, 3.25]`，
  其余 511 lanes 为 +0；B 8 行完全相同（复制 B[0,:]），B[0,:5] =
  `[-0.0, 2.0, 1e-10, -1e-10, 1e-20]`，lane511=1e20。
- 独立参考：`acc=+0.0`；`prod=rn(A[m,0]*B[m,i])`；
  `C[m,i]=rn(acc+prod)`；两个 f32 运算，顺序 MUL→ADD，无 FMA。
- 结果：`expected.bin` 16384 B 逐字节相等，`max_abs=0.0`，8 行全部有限；
  expected SHA `e751b161...` 与输入 SHA `3efc6fd9...` 均与产物/笔记一致。
  8 行全部有效、全部比较，无 undefined 行。由于 A rows2/3 为 `+0.0/-0.0`，
  其输出均为 +0，故按位共有 7 种行值；这是符号零用例，不是未定义输出。
- B 8 行复制会掩盖 B 行映射错误；A/C 行映射仍可暴露（作者已列风险），
  单一窗口若仅行错位需按作者失败分诊先查 dispatch/tensor 行选择。

## 4. 11 个 strict error 审计（登记前）

独立运行 `xmnpu_guard.py elf/plan`（未登记时；`--no-waiver` 同）：
`errors=11`（2 条聚合 finding 的 count 和）、`warnings=0`、`infos=1`；
`--summary` 的 finding 数（`n_errors`）为 2，实例数为 11。

| finding | count | 位置 | 处理 |
|---|---:|---|---|
| `ISA_CTRL_UNVERIFIED` d4c/06 | 2 | word 54、71（guard 汇总报 0x1b0） | policy-only；stock DemoAdd markers；无新控制形式 |
| `ISA_SYNC_UNVERIFIED` d60 | 9 | word 19,39,51,52,53,62,69,70,82 | policy-only；全部既有已知未验证变体 |

9 个 d60 的精确 `(b4,b5l)` 归类（`reg=0, low=0`；均命中
`SYNC_VARIANT_TABLE`，均不等于 `VERIFIED_SYNC` 的 `(0x01,1)`）：

| (b4,b5l) | 数量 | words |
|---|---:|---|
| (2,1) | 3 | 19,39,82 |
| (0,3) | 1 | 51 |
| (2,3) | 2 | 52,70 |
| (1,7) | 2 | 53,69 |
| (1,4) | 1 | 62 |

因此 11 实例均为 **既有 policy-only 形式，不是新形式**；没有修改
`VERIFIED_SYNC`、没有添加全局 waiver，也没有改变 `DEVICE_FAILED`/旧冻结表。
登记精确 SHA 后，strict=11 waived（policy findings 降为 waived WARN），
`--no-waiver` 必然仍为 11 errors；这是精确登记机制，不是新形式豁免。
（注：lead 的“9×d60 b4=0x2 b5l=1”是 guard 聚合显示的首个样例；
9 个 d60 实际有上表五种已知变体，`ISA_SYNC_UNVERIFIED` 的 count=9 正确。）

## 5. plan / meta / ABI 与 host-only 检查

plan 5 条非注释语义行（757 B）：

```text
buf ab 32768 zero
subbuf a ab 0 16384
subbuf b ab 16384 16384
buf c 16384 zero
node n0 probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf ProbeGemmAb2aM8K1N512F32 \
  arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1 \
  arg=tma:b:3:1:512,1,1:512,8,1,1:512,1,1,1 \
  arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1 \
  arg=u32:0 arg=u32:0 arg=u32:0 block=512 dispatch=8 traversal=0 shared=0x20000
```

独立检查确认：3 个 TMA 描述符 gid=0/1/2（fmt=3，P1=512×1×1，
P2=512×8×1×1，P3=512×1×1×1），3 个 `u32:0`，A/B 共享父 buffer
`ab`（32768 B）的 subbuf a/b，各自 16384 B，c 16384 B；block=512、
dispatch=8、grid=1、traversal=0、shared=0x20000；无 deps/count/loop。
`--check` 系列：

- `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab2.py --check`：
  `AB2a CHECK: OK (artifacts/recipe)`，plan strict PASS，`AB2a GUARD: PASS
  (strict precheck)`，rc=0（不跳过 guard）。
- `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab2_run.py --check`：
  `AB2a RUN PRECHECK: PASS`，rc=0；无 adb 调用、无 `--skip-guard`。
- 登记后 guard ELF/plan strict：ELF `PASS (strict=True errors=0 warnings=11
  infos=1 waived=11)`；plan `PASS (strict=True errors=0 warnings=0 infos=0
  waived=11)`；`--no-waiver` 两者均 `FAIL errors=11 waived=0`。
- `meta.json` 的 `guard.status` 仍是作者生成时的 `unregistered`；按写范围
  未改 AB2a 产物/作者笔记，本审查与 §9.65 记录实际登记状态。

## 6. guard 登记内容

- `REVIEWED_P1_ELF_SHA256`：`tools/xmnpu_guard.py:846`（AB2a ELF SHA 注释
  `:839-846`）；`BASELINE_PLAN_SHA256`：`:1481`（AB2a plan SHA）。
  未加入 `DEVICE_FAILED_*`，旧 S1/AB0/AB1a/AB1b 条目和冻结表未动。
- 模板契约：`gemm_probe_ab2a_3desc_f32`（`TEMPLATE_CONTRACTS`
  `:4456-4472`），`TEMPLATE_ELF_CONTRACTS` 精确 SHA 映射 `:4554-4555`；
  该名称与 `meta.json` 的 `template` 一致（lead 文中 `gemm_probe_ab2a_f32`
  为示例名，实际采用含 `3desc` 的精确名）。
- 词表/checker：AB2a 常量与 `_ab2a_expected_words()` `:7654-7727`；
  `_tp_check_gemm_ab2a` `:7729-7811`；`_tp_run_contract` 分发 `:8885`。
  检查包括精确 128 词、ABI/info/arg、kernel 名、d44/a00/a20/marker 位置、
  T=9/T=2、无 d02/d54、d60=9，以及 `TEMPLATE_BODY` 精确比较。
- plan 硬门 `_ab2a_plan_node_check` `:10892-11045`：6 args、TMA gid/格式/
  box 512×1 与 tensor rows 8、3 个 u32:0、subbuf/parent/c buffer、
  block/dispatch/grid/shared、精确 5 行语义 layout、node n0/deps 空、ELF
  token；`validate_plan` hook `:11904`。plan-SHA waiver 不会跳过此结构门。
- `NONWAIVABLE_CODES` 新增 `PLAN_GEMM_AB2A_ARGS/TMA/U32/BUFFER/LAUNCH/SHA/LAYOUT`
  （`:1708-1718`）。
- 新测试 `TestGemmStaticAb2aPolicy`（`tools/test_xmnpu_guard.py:7401-7634`，
  4 个用例）：登记/模板状态、128 词负例（word8、d44、markers、body、T=9/T=2、
  a20、exit、count/d4c02、截断、ABI/kernel）、旧变体不可复用、plan 负例
  （SHA、args 数、TMA gid/box、u32/u64、buffer、subbuf offset、额外 buf、
  node id、launch/shared）。
- 仍保留的边界：`validate_template_policy_elf` 仅支持既有 TileIR 分支，
  未把 AB2a 纳入该入口；AB2a 由精确 SHA、`validate_template_elf` 自动
  契约与 plan 硬门守门。未修改 `VERIFIED_SYNC`、全局 waiver、旧 plan/SHA。

## 7. 测试与回归证据（2026-12-24）

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` | **204 tests OK**（含新 4 个） |
| `tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` | **65/65 OK** |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab2.py` | **269/269** |
| `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab2.py --check` | **PASS（guard strict，不 skip）** |
| `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab2_run.py --check` | **AB2a RUN PRECHECK PASS**（无 adb） |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab1.py` | 454/454 |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab1b.py` | 342/342 |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab.py` | 250/250 |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_static.py` | 1145/1145 |
| registry / device 旧测试 | registry 7/7；static device 74/74；AB0 device 66/66；AB1 run 8/8；AB1b run 9/9；AB2 run 9/9 |

全部为本地/离线测试；未触 adb、设备、runner 或远端，未 commit。

## 8. 风险、窗口前置与失败冻结

1. **device-only 组合**：T=9 的 4B uniform A 窗口读取在 3 描述符 DemoAdd
   setup（offset 0）+ box512×1 + dispatch=8 + 8 行 C、subbuf 输入绑定尚未
   真机上机；此前分别是 AB1a（2 描述符/T=9）和 DemoAdd（3 描述符）验证，
   不能替代本组合。**未登记前不得上机；本次登记后仍须 lead 单窗批准。**
2. **B 行复制**：8 行 B 相同，B 行映射错误会被复制掩盖；A/C 行映射仍可
   暴露。A rows2/3 为 ±0，期望仅为 +0，亦不能区分这两行的行选择。
3. **store/同步**：沿用 stock DemoAdd 的 `a20 T=0` + sync7/sync3；
   `d60` 9 个既有未验证变体与 2 个 d4c/06 只在 DemoAdd 原语上有设备
   先例，本 kernel/几何组合未实测。`word8` 为 load-config，不是 d44；
   未以 word8 d44 作门。
4. **窗口条件（建议）**：lead 单独批准；窗口前重跑 guard ELF/plan strict
   与 `xmnpu_p2_gemm_ab2_run.py --check`（不得 skip guard），pin 6 文件 SHA；
   单次、持锁（`.devlock`）、timeout 30、先健康检查（boot_id/uptime/root）
   与结束清理；只比较 `out[0:16384]` 全 8 行；不重试、不切变体；失败即把
   AB2a ELF/plan SHA 冻结并保留 evidence/guard 输出，不再开窗。
5. **full AB2 边界**：本候选只验证 3 描述符 ABI/slots、3 u32、T=9 A 标量
   4B、box1+dispatch=8 的 8 行选择和 8 行 C store；B box8、3 描述符 8 行
   C_SETUP、K=8 累加、每行 8 次 MUL/ADD 均未实现，不能作为 full AB2
   性能/正确性证明。

## 9. 备注

- 未改 AB2a 产物、`tools/xmnpu_p2_gemm_ab2.py`、`tools/test_xmnpu_p2_gemm_ab2.py`、
  `notes/xmnpu-p2-gemm-ab2.md`；未改 `DEVICE_FAILED_*` 或旧冻结 SHA。
- 作者笔记中的 `guard.status=unregistered` 与登记前 guard 数字是作者
  提交时状态；本审查和 `notes/xmnpu-guard.md` §9.65 为准。
- 本文件独立 NumPy 复核不 import 生成器/作者 expected 生成器；word 列表由
  ELF 独立解码并与 DemoAdd stock 切片对照。

## 10. 真机单窗结果（2026-12-24，lead）

- guard 登记后由 lead 新增 AB2a 专用 runner `tools/xmnpu_p2_gemm_ab2_run.py`
  与 `tools/test_xmnpu_p2_gemm_ab2_run.py`（9/9）；`--check` 为
  `GUARD ... PASS (strict=True errors=0 waived=11)` /
  `AB2a RUN PRECHECK: PASS`（不 skip guard、不触 adb）。
- 唯一单窗（2026-12-24 08:27:28）**PASS**：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_ab2a_20261224_082728/`；attempts=1、
  retry=false、variant_switch=false、runner adb_rc=0/rc=0（0.125 s）；plan
  nodes=1/edges=0、args=6、dispatch=8；out 16,384 B、out sha
  `e751b1614f0e3dd1df206882350a8e7ea1fc938639ceef03b86c369348a081ef` == expected，
  `out[0:16384]` 全 8 行逐字节相等；health before/after ok、boot_id `26dedf3e…`
  未变、uid=0、remote cleanup rc=0；无 FROZEN。
- 本次仅回填真机结果，不改变 §1–§7 独立复核与 guard 登记项；strict 仍
  waived=11、`--no-waiver` 仍 FAIL 11，`DEVICE_FAILED_*`/旧冻结表/loop8
  fail-closed 均未改。§8.1/§8.2 的 B 行复制掩盖与 A rows2/3 ±0 限制仍在：
  AB2a 单窗不证明 full AB2（B box8、3 描述符 8 行 C_SETUP、K=8 累加）。
