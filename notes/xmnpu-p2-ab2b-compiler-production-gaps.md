# Q47：AB2b 探针硬件语义 → xmnpu 通用编译器/内核生产化路径差距审计

> **2026-12-29 更正注（Q105/Q110/Q111，R139 集成）**：本笔记含历史阶段判断；其中“M8N 生产默认/安全默认/推荐 M8N 生产化”等表述以 Q105/Q110 为准更正为：M8N 为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI，非当前生产默认）；通用 GEMM 默认仍 **Route A**。AB2b 全解/P0-B2' 未验证；Gate M2 未达成不变。

- 任务：Q47 只读离线审计（主机侧，不触设备、不改代码、不 push）。基线 main `cf7dcee`，分支 `qwen/p2-ab2b-compiler-gap`。
- 输入：AB2b-B8/M8N 真机 PASS、W2 单窗 FAIL 与 Q46 复核、W3 设计（beam `4cd20e6`）、各 AB2b 笔记与主仓 `notes/xmnpu-p2-tma-production-gap.md`、roadmap、toolchain status；代码库 `tools/xmnpu_*.py` 与 `tools/npu/`。
- 结论范围：仅离线代码/笔记审计，**未触设备、未新增真机证据**；所有设备结论引用既有笔记/分支记录。

## §0 结论摘要

1. M8N（8 节点共享 B box8、每节点 dispatch=1、K=8 静态展开）已真机 PASS（out 16384B 逐字节一致，2026-12-29 00:39），是**当前唯一全 8 行 bit-exact 的 f32 GEMM 证据**；但其安全性来自每节点 dispatch=1，**完全绕开未解码的 dispatch 行偏移语义**。
2. 生产 GEMM **已有一条设备验证路线**（MatMul/Gemm rank-2 → convgen 1×1 stock conv，f16，dev-verify 单窗 PASS，max_abs 0.00088）；AB2b 3-desc f32 路径是**固定几何手写探针**，不能作通用生产 GEMM。
3. 生成式内核后端（tilegen/tileir）**硬限 box_rows=1 且拒绝 row_tiles>1**，无法发出 B box8；runner 的 TMA 描述符生成是通用的（box8 可用），阻塞在**无 lowerer/内核生成器发出它**，而非描述符格式。
4. Gate M2（生成式 GEMM/Conv 覆盖、性能≥手写 70–80%）**未达成**；v1.0 验收 3 PARTIAL。AB2b 探针价值=受控事实与未来生成式后端的模板，不是生产路径本身。

## §1 证据分级

### L1 已真机验证事实（可引用）
- **AB2a**（2026-12-24）：3-desc DemoAdd ABI（TMA slots 0/2/4 + u32 slots 6/7/8）、box512×1+dispatch=8、M=8/K=1/N=512 f32，C 全 8 行 16384B 比较。合同 `gemm_probe_ab2a_3desc_f32`（`tools/xmnpu_guard.py:7758`），waived=11。
- **Probe-A**（2026-12-28）：B box2+dispatch=1，C row0 2048B 逐字节；rows1..7 读 +0（硬件写满 8 行但合同只比 row0）。合同 `tma_probe_a_b2_f32_plan`（`tools/xmnpu_guard.py:7798`）。
- **AB2b-B8**（2026-12-28 22:54）：B 窗口 `[0x8000,0xC000)`+B box8（0x4000B）+K=8 静态展开（8 轮×8 词 MUL+ADD 无 FMA）+192 词/3168B+dispatch=1，C row0 2048B 逐字节一致；B 8 行全参与（各行互异，错行可检）。合同 `tma_probe_ab2b_b8_f32`（`tools/xmnpu_guard.py:7835`）/`…_plan`（:7841），waived=18（比 AB2a 多 7 个 sync4，同种 d60 未解码形式）。C row1..7 undefined；f00/f10 语义未解码。
- **M8N**（2026-12-29 00:39，窗 ts 20261229_004200）：8 节点 n0..n7 共用同一 192 词 ELF（与 B8 逐词相同，仅 kernel/module 名改 `ProbeAb2bM8K8N512F32`）；节点 d：A subbuf `a<d>=ab+d*2048`、C subbuf `c<d>=c+d*2048`、B 共享 subbuf `b=ab+16384`（16384B）；A/C 3-desc box1，B box8 窗口 `[0x8000,0xC000)`；每节点 dispatch=1、block=512、grid=1、traversal=0、shared=0x20000，6 参数（3 tma+3 u32:0）；ab 32768B、c 16384B。out.bin 16384B sha `6a421aa8…` == expected，16384/16384 bit-exact，undefined_rows=[]。合同 `tma_probe_ab2b_m8k8_f32`/`…_plan`，waived=18，新错误码 `PLAN_AB2B_M8N_{SHA,ELF_SHA,ARGS,TMA,U32,BUFFER,LAUNCH,LAYOUT}`。oracle 独立逐步 f32 两步舍入无 FMA：`acc=+0.0f; prod=rn_f32(A[d,k]*B[k,i]); acc=rn_f32(acc+prod); C[d,i]=acc`。runner 未改源码（plan 解析原生支持多节点+subbuf 别名）。
- **W2**（单窗 FAIL，ts 20261229_011000）：dispatch=2+B box8+K=1 单节点。Q46 复核：row0 逐位=2*B0；row1 逐位=6*B0=3*B1=2*B2（≠3*B0 预期，448/512 lane 异）；rows2..7 全零（6×2048B 0x00）；NaN/Inf=0。**C store 行偏移=d 字节级证明**（H5 否证）。
- **c29 先验**（2026-12-21，task-59）：TMA 多行 box 行起点=blockIdx（单位步长）而非 blockIdx*rpb；box rows>1 只重叠访存、不能做不重叠多行 tile。记录于 `tools/xmnpu_tileir.py:573-592` 与 `notes/xmnpu-multiblock.md:64`（p3[1] 必须=1）。
- **conv GEMM 路径设备验证**（2026-12-28 21:14）：静态 f16 MatMul→stock 1×1 conv 单窗 PASS（`tools/xmnpu_dev_verify_gemm_conv.py`，`notes/xmnpu-dev-verify-gemm-conv.md`）：runner RUNNER_RC=0、LOCK_ACQUIRED、elapsed_s=0.104；guard plan/elf PASS waived=31；设备 f16 输出 vs f32-logical 参考 max_abs=0.0008828639984130859（limit 0.0884）PASS、vs f16-operand 参考 max_abs=0.0005035400390625 PASS；boot_id 不变、无条件清理完成。**仅单窗本地证据**（1 形状/1 节点/1 stock ELF/1 次执行），不代表全模型通过。
- **静态 GEMM 家族（负证据）**：P-G1 gemm_probe_f32 设备 FAIL（2026-12-23 08:14 rc=8）；P-G1-S1 静态 K1 FAIL（13:26 rc=0 输出错）；P-G1-S1b 几何匹配 K1 FAIL（14:30 rc=0 row0 错）。guard 记录为设备失败证据（`tools/xmnpu_guard.py:495,546-573`），**不可复用**。

### L2 推断（一致但未直接测量）
- W2 源行偏移（A/B 行偏移）发生——与观测一致但无内存 trace；B 读取仍在 8 行缓冲内。
- B 窗口 0x8000 立即数语义（M8N 笔记 §6.1：窗口 0x2000→0x8000 搬运是待测假设，M8N 一次性验证组合但未解码字段）。
- dispatch 行偏移泛化到其他几何/dispatch（L3）。

### L3 未测/阻塞
- **C box>1 / C_SETUP**：AB2b-C8 BLOCKED——3-desc C_SETUP 恒 23 词、f10=0x1006、C 恒 box1（DemoAdd stock [73:96]）；AB2a/B8 共用同一 C_SETUP，C 逐行写出来自 dispatch 而非 C_SETUP 行数；唯一 8 行 C_SETUP 先例在 2-desc unary（`tools/xmnpu_p2_gemm_ab1.py` AB1_STOCK_WORDS[106:130]，24 词、f10=0x100c、窗口 0x10000），21/21 对齐前置词全不同不可搬。候选 C box8 窗口 `[0x4000,0x8000)` 仅几何不重叠推断。
- **f00/f10 bitfield 语义未解码**：`tools/xmnpu_isa.py:236-237` 仅 ISA 分类（0xF00/0xF10 CFG low-imm-only）；`tools/xmnpu_asm.py` 无解码/编码器；`notes/xmnpu-isa-draft.md:233,255` "具体字段未解"。gather 反例：f10 固定 0x1a00e 而 P3[1] 1..128→f10 低字段≠box 行数。不建议盲扫。
- **K>1×dispatch>1**：W3 未执行；单节点 dispatch=8/K=8 不安全（若 dispatch 对 B 施加 +1 行偏移，K=8 内部 B 行 d..d+7 越界）。
- **dispatch 行偏移函数形式**（d vs 2d vs d+1）：需 dispatch≥3（W4a）或 W4。
- **偏移施加位置**（TMA 源行选择 vs VMEM 读地址 vs 描述符立即数）：W2/W3 均不可区分（两机制对单行读取预言相同输出）；需 K≥2 或多行读取探针。
- **FMA vs 两步舍入**：K=1 acc=0 时 rn(a*b+0)=rn(a*b) 数学不可区分（W2/W3 同限制）；需 K≥2 或非零 acc。
- **性能**：无受控 A/B（K=8 静态展开 vs dispatch=8×box1 vs conv 路径）；探针耗时为记录值非结论。

## §2 生产化差距清单（file:line + 级别 + 前置/风险）

| # | 差距 | 现状（file:line） | M8N/AB2b 生产需求 | 级别 |
|---|------|------------------|------------------|------|
| G-P0-1 | 无 GEMM/MatMul IR 节点 | `tools/xmnpu_graph_compiler.py:233-273` OPS 无 gemm；GEMM 仅经 `tools/xmnpu_lowering.py:7318 _lower_gemm`→`tools/xmnpu_convgen.py:1365 lower_gemm`→1×1 conv f16 | AB2b f32 3-desc 路径需新 IR 节点 + lowerer | P0 |
| G-P0-2 | 192 词 K=8 静态展开内核仅手写探针 | `ds/p2-ab2b-m8n:tools/xmnpu_p2_tma_probe_m8n.py`（1161 行）；`tools/xmnpu_tilegen.py:72` LIMITS box_rows=1；`tools/xmnpu_tileir.py:573-592` 拒绝 row_tiles>1 | 生成式后端能发 B box8 + K=8 展开 | P0 |
| G-P0-3 | B box8 描述符 + 窗口 0x8000 无生产 lowerer | `tools/xmnpu_tileir.py:28-29` 硬编码 B 窗口 0x2000；runner `tools/npu/src/xmnpu_kgraph_run.cpp:851-878 build_tma_desc` 通用（box8 可用，M8N 已验证） | lowerer 发出 B p2/p3 rows=8 + 0x8000 窗口 | P0 |
| G-P0-4 | 8 节点共享 B 布局无 lowerer | `tools/xmnpu_graph_compiler.py:555-566 add_alias`/`:1224-1234` plan writer subbuf 可用；runner `xmnpu_kgraph_run.cpp:1544-1555` subbuf 可用；但无 op 发出 8 GEMM 节点共享 B+逐节点 A/C 行 subbuf（M8N plan 手写 `m8n.py:150-172`） | IR/lowerer 产出 M8N 布局 | P0 |
| G-P0-5 | M8N/W2 guard 合同未合并 | ds 分支 +387/+517 行；main 仅 AB2a/Probe-A/B8（`tools/xmnpu_guard.py:7835/7841/:4521`） | 合并 M8N 合同 + REVIEWED_P1 + TEMPLATE_CONTRACTS 注册 | P0 |
| G-P1-1 | oracle/interpret 缺口 | M8N oracle 为独立标量 f32 两步舍入（`m8n.py`）；`graph_compiler.interpret()` 不覆盖 AB2b 3-desc f32 GEMM；生产精度契约 f16 atol/rtol Path C ≠ 探针 bit-exact f32 | interpret 覆盖 + 精度契约声明 | P1 |
| G-P1-2 | guard 通用 TMA 解析不校验 p3[1] 与 f00/f10 一致性 | `tools/xmnpu_guard.py:9710-9725` 仅查 p3[2]∈{1,4}；waiver 静态文案 "device NOT RUN" stale（`:872`，Q46） | 补 p3[1]/f00/f10 校验 + 文案更新 | P1 |
| G-P1-3 | 测试未合并 | M8N 15 项 + W2 18 项在 ds 分支；QA 26 项不含 | 合并测试入 QA | P1 |
| G-P1-4 | runner 设备二进制 SHA 须窗前沿持锁重测 | Q45 G1：仓库副本 sha `6cccfb7a…` vs 2026-12-23 设备实测 `ae37d85a…` | 每窗前持锁重测，不符 fail-closed | P1 |
| G-P2-1 | 性能无受控 A/B | 无 K=8 静态展开 vs dispatch=8×box1 vs conv 路径对比；验收 3 PARTIAL | 受控频率/多次/同精度 A/B | P2 |
| G-P2-2 | 文档/SDK 入册 | M8N/W2 笔记与合同未同步 main/sdk/roadmap | 同步入册 | P2 |

## §3 M8N opt-in 替代候选接入方案（非生产默认）

> 2026-12-29 口径更正（Q105/Q110/Q111）：M8N 为已设备验证的探针专用/opt-in 生产替代候选（无 IR/lowering/CLI），**非当前生产默认**；通用 GEMM 默认仍 Route A。下文“M8N 安全默认/生产默认”表述均按此更正理解。

**Route A（推荐，最小增量）——复用现有设备验证 conv GEMM 路径**：MatMul/Gemm rank-2 → `xmnpu_lowering._lower_gemm`→`convgen.lower_gemm(rows=True)`→1×1 stock conv（f16）。已有 dev-verify 单窗 PASS + `test_xmnpu_gemm_chunking` 67 项 + `test_xmnpu_onnx_matmul_rank2_m`（主机 interpret）。**无需 AB2b**。落地步骤：ONNX MatMul/Gemm→importer（`xmnpu_onnx_importer.py:3293/3337`）→lowering→compile_model(precision=f16)→plan/ELF。最小可验证增量：离线测试 + 可选单窗（复用 `xmnpu_dev_verify_gemm_conv.py` 框架），验收口径不变（f16 atol/rtol Path C）。风险：exec MACs≈16–16.1× 逻辑 MAC（1×1 conv 宽度对齐固有开销），性能未宣称。

**Route B（AB2b M8N 作 f32 GEMM 生产路径）**：需新 IR 节点 `gemm_f32_ab2b` + lowerer（8 节点共享 B 布局）+ 192 词内核生成器 + guard 合同合并 + oracle + 测试。 effort 大，且 B box8/dispatch 语义仍有推断成分。**前置**：W3 解 H1/H2 或接受 M8N 的 dispatch=1（无 dispatch 偏移，避开未解语义）。M8N 是固定几何（M=8,K=8,N=512）探针，**不能作通用 GEMM**；通用 GEMM 需生成式内核（Gate M2），被 f00/f10/C box>1/dispatch 语义阻塞。

**是否复用现有 P2 GEMM 静态/动态路径**：静态路径（gemm_static K1-K3、S1/S2/S1b）设备 FAIL 冻结为负证据，**不可复用**；conv 动态路径（lower_gemm→1×1 conv）设备验证，**可复用**为生产 f16 GEMM 路径；AB2b M8N 设备验证但固定几何探针，**可复用**为受控事实+模板，非通用路径。guard/waiver 影响：M8N waived=18（7 个 sync4 同种 d60 未解码形式），与 AB2a/Probe-A waived=11 不同，合并时需注册新合同与错误码。

## §4 单节点 dispatch 路径（W3/W4）后续候选条件

- **W3**（dispatch=2，非线性哨兵 A[d,0]=2^(d+1)、B[r,0]=1、B[r,1]=r+2，复用 W2 128 词 ELF，比较 4096B）：解 H1/H2（A+1/B+1 vs A+0/B+2）。前置：lead 批准单窗、runner SHA 重测、boot_id 钉扎 `26dedf3e-…`、.devlock 持锁、timeout 30、单次无重试。
- **改变设计的 W3/W4 证据**：
  - W3 row1 L=4,R=3（H1 确认：A/B/C 均+1）→dispatch 行偏移=d（单位步长），与 c29 先验一致；W4a（dispatch=8 K=1）可验 d=0..7。
  - W3 row1 L=2,R=3/4（A 不偏移、B +1/+2）→B 步长语义不同；单节点 dispatch=8 K=8 可能 OOB；优先 M8N。
  - W3 NaN/0/hang→OOB 或非法读取；停止，保留 M8N。
  - W4a（dispatch=8 K=1）证明 B 行在范围且 K 循环不越界→W4b（dispatch=8 K=8，192 词 B8 ELF）可考虑；否则保留 M8N。
- **关键**：单节点 dispatch=8/K=8 目前不安全（若 dispatch 对 B 施加 +1 行偏移，K=8 内部 B 行 d..d+7 越界）。M8N 仅为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）。W3 不能区分偏移施加位置（TMA 源 vs VMEM 读地址，两机制对单行读取预言相同输出）；K≥2 或多行读取探针才能区分。W3 K=1 acc=0 时 FMA 与两步舍入数学不可区分（同 W2 限制）。

## §5 未决阻塞与所需权威证据/最小探针

| 阻塞 | 现状 | 所需权威证据/最小探针 |
|------|------|----------------------|
| f00/f10 bitfield 语义 | 未解码（`xmnpu_isa.py:236-237` 仅分类；`xmnpu_asm.py` 无编解码） | 权威参考样本或设备差分；不建议盲扫；最小探针=受控字段变化于已注册 SHA（需 lead 批准） |
| C box>1 / C_SETUP | C8 BLOCKED（3-desc C_SETUP 恒 23 词、f10=0x1006、C 恒 box1） | 3-desc C box>1 参考样本或新 C_SETUP 推导；候选 C box8 窗口 [0x4000,0x8000) 仅几何推断 |
| B 窗口 0x8000 语义 | 立即数语义推断（M8N 验证操作但未解码字段） | 权威样本或受控窗口差分 |
| dispatch 行偏移语义 | W2 H1/H2 不可区分；偏移函数形式未定 | W3 非线性哨兵解 H1/H2；dispatch≥3（W4a）解函数形式 d vs 2d |
| 偏移施加位置 | TMA 源 vs VMEM 读地址不可区分 | K≥2 或多行读取探针 |
| 性能 | 无受控 A/B | 受控频率、多次运行、同精度 A/B（K=8 静态展开 vs dispatch=8×box1 vs conv 路径） |

## §6 R120 补记（2026-12-29）：AB2b-W4a 单窗 PASS 后的生产化阻塞

- W4a（dispatch=8、K=1、B box8，复用 W2 ELF）于 `20261229_031000` 单窗 PASS：`h1_exact` 全 8 行 16384B 逐字节一致（`out_full_sha256=66878cb4…`），attempts=1、cleanup ok、无 FROZEN。Q53 安全审计有条件批准、无 P0（P1 残余：d=7 14336B OOB 读、health 无型号/版本；P2 三项非阻断待修）；Q54 独立复核无 P0/P1（低-1 归档路径已在 W4a 笔记 §10 补注；低-2 静态产物为跑前态非矛盾）。
- 语义收敛（有界）：W2 FAIL → W3 PASS（H1）→ W4a PASS（dispatch=8/K=1 全 8 行，行偏移=d 单位步长，d=0..7 不 fault），但**不外推** K=8、其它几何/dispatch、f00/f10 真语义或通用 GEMM；W4b（dispatch=8、K=8）未做。
- 生产化阻塞未变：M8N 仍为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；C8 仍阻塞（`c8_blocked=true`，无 3-desc C box8 合同/实例）；B box8 描述符/窗口 0x8000 无生产 lowerer（`tools/xmnpu_tileir.py` 硬限 box_rows=1/box1）、8 节点共享 B 布局无 lowerer、oracle/interpret 不覆盖 AB2b 3-desc f32、测试未入 QA、文档/SDK 入册本批推进；Gate M2 未达成，v1.0 验收 3/4 PARTIAL。
- 后续：Q53 P2 三项（runner 91/92/93 回显 RUNNER_RC、`classify_output` 死参数、健康/boot_id 负例落测试）建议 W4b 前一并修；W4b/性能/生产路径需另行批准与设计；C box>1/C_SETUP、型号/版本断言、单一 runner pin 为残余风险。

---
## §7 R121 补记（2026-12-29）：W4b 决策与 Q55 字段结论

- **Q55《TMA 字段假设》结论被采信**：B box8 f00=0x10 已被设备验证（与 box1 相同）；f00/f10 语义未解码；f00/f10 低字段不是 box 行数编码（行数由 plan P3[1] 承载）；C box>1/C_SETUP 零样本（2-desc C_SETUP 不可照搬）；dispatch 行偏移=box 起点行=blockIdx 单位步长（W3/W4a 支持，泛化未证）；H0 已否证、H1/H3 待证；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）。
- **W4b 设计结论**：不建议 W4b-full（单节点 dispatch=8+K=8；H1 下 d≥1 越 8 行 B tensor，d=7 读 14336B 超，无安全 oracle）；M8N（8 节点×dispatch=1×K=8）为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111），后续可泛化 K-loop+C box1；W4b-lite（dispatch=2+K=2）仅可选机制探针，需新 K=2 ELF/合同与 lead 单独批准，不阻塞生产。
- **W4a Q53-P2 三项修复已落地**（runner exit 91/92/93 标签与 RUNNER_RC 回显、删 VALID_OUTPUT_BYTES/classify_output 死参数、测试 34→46）；合同/SHA/waiver 不变；Q53 P1 残余（d=7 14336B OOB 读可接受、device_health 无型号/版本检查）仍在，未升格为验收 PASS。
- **能力边界不变**：W4a 仅单窗受控探针（非生产），M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W3 PASS、W2 FAIL（K=2）、C8 阻塞；f00/f10 真语义、C box>1、K=8、C 多行、AINR 几何仍缺；2-desc C_SETUP 不可照搬；验收 3/4 仍 PARTIAL、Gate M2 未达成。详见 `notes/xmnpu-toolchain-status.md` §175 与 `notes/xmnpu-p3-sdk-sync-20261229-r121.md`。

_最后更新：2026-12-29（R121 补记 W4a Q53-P2 修复、W4b 决策与 Q55 字段结论；基线 c45838b）。_