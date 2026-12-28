# P2-AB2b-M8N 生产化接入设计（只读离线，基线 main 6a118e5 / R126）

## 0. 决策与范围

推荐 **(a) 固定几何 M8N opt-in 路径**作为首个 M8N 生产化里程碑；(b) 通用 f32 GEMM 生成式路径被 f00/f10、C box>1、B 窗口、dispatch 语义阻塞，暂不做；(c) Route A（f16 conv GEMM）仍为默认生产 GEMM，M8N 不替代、不宣称 Gate M2/v1.0 达成。理由：M8N 是唯一全 8 行 bit-exact f32 GEMM 证据（16384/16384，2026-12-29 00:39）；dispatch=1 完全避开未解码的 dispatch 行偏移；固定几何 M=8/K=8/N=512 可控；可复用 192 词 ELF + 8 节点共享 B 布局；工程成本低；不改验收口径。范围边界：仅 M=8,K=8,N=512 f32、8 节点共享 B、A/C box1、dispatch=1；opt-in，默认关闭；不覆盖通用 GEMM、C box>1、dispatch>1、K>8/split-K、批/多 tile。

## 1. 现状证据

- M8N 单窗 PASS：out 16384B sha `6a421aa8…` == expected；8 节点 n0..n7 共用 ELF（192 词/3160B，sha `fa430f55…`）；A subbuf `ab+d*2048`，C subbuf `c+d*2048`，B 共享 `b=ab+16384`（16384B）；B 窗口 `[0x8000,0xC000)`；launch `block=512 dispatch=1 traversal=0 shared=0x20000`；guard 合同 `tma_probe_ab2b_m8k8_f32`/`…_plan`；waived=18；runner 未改（subbuf 原生支持）。
- 先验：B8 PASS；W2 FAIL（C store 行偏移=d）；W3/W4a PASS（H1）；W4b-full 不建议；W4b-lite 可选未做；Route A f16 conv GEMM 单窗 PASS（max_abs 0.00088）。
- 阻塞语义：f00/f10 未解码；C box>1/C_SETUP 零样本；B 窗口 0x8000 为推断；dispatch 行偏移泛化未证；K>8/split-K 无证据。

## 2. 设计细节（opt-in 固定几何）

### 2.1 IR/API
- 不新增通用 GEMM IR 节点（避免与 Route A 冲突）；新增 opt-in op `gemm_f32_m8k8_ab2b`（或图模板），约束 M=8,K=8,N=512、f32、A[M,K]/B[K,N]/C[M,N] row-major、首版无 bias/激活；诊断：几何不符 → `E_GEMM_M8N_GEOMETRY`；不支持属性 → `E_UNSUPPORTED_ATTR` fail-closed。graph_compiler 注册 + `interpret()` 覆盖。

### 2.2 入口与 opt-in
- CLI/API 标志 `--gemm-backend {conv,ab2b-m8n}` 默认 `conv`（Route A）；或独立模板路径；plan metadata 记录 backend；M8N 需显式 opt-in 且 guard PASS。

### 2.3 Lowering 发出 8 节点共享 B
- plan：buf `ab` 32768B（A 8×2048 + B 16384）、buf `c` 16384B；subbuf `a<d>=ab+d*2048`（2048B）、`b=ab+16384`（16384B）、`c<d>=c+d*2048`（2048B）；8 节点 n0..n7，每节点 6 args（3 tma + 3 `u32:0`），launch `block=512 dispatch=1 traversal=0 shared=0x20000`。
- TMA：A/C box1（`512,1,1`/`512,8,1,1`/`512,1,1,1`）；B box8（`512,8,1`/`512,8,1,1`/`512,8,1,1`），窗口 B `[0x8000,0xC000)`、A `[0,0x800)`、C `[0x4000,0x4800)`。
- 内核：复用 192 词 K=8 ELF（sha `fa430f55…`，仅 kernel/module 名 `ProbeAb2bM8K8N512F32`）；输入 A[d,k]=2^(d+k)；oracle 两步 rn f32 无 FMA。
- 文件/函数：`xmnpu_graph_compiler.py`（OPS+interpret+plan writer subbuf，`:555-566 add_alias`、`:1224-1234`）；`xmnpu_lowering.py:7318 _lower_gemm` 分支；`xmnpu_convgen.py:1365 lower_gemm`（conv 路径不动）；`xmnpu_guard.py`（合同注册 `:8058/8064`、plan-check `:12384-12825`、`REVIEWED_P1 :742`）；runner `xmnpu_kgraph_run.cpp`（subbuf `:1544-1553`、`build_tma_desc :851-878`，无改动）。

### 2.4 192 词内核/参数复用
- 复用 ds 分支 ELF 逐词相同于 B8；guard exact-SHA + non-waivable `PLAN_AB2B_M8N_*`；waived=18（2 ISA_CTRL + 16 ISA_SYNC）不变；`--no-waiver` FAIL 18 为设计预期。

### 2.5 guard 合同
- 合并 M8N 合同（ds 分支）入 main：`AB2B_M8N_CONTRACT`/`…_PLAN`、`_tp_check_gemm_ab2b_m8n`、`_tma_ab2b_m8n_plan_node_check`（27 行 plan）、新错误码 non-waivable、`REVIEWED_P1_ELF_SHA256` 新条目、`TEMPLATE_CONTRACTS` 注册、`_tp_run_contract` 分支、marker n0..n7。
- p3[1]/f00/f10：当前 guard 仅查 p3[2]∈{1,4}（`:10276-10283`）；M8N 路径可做 p3[1]∈{1,8} 等值校验（基于注册值，不解码）；f00/f10 仅等值、不解码；waiver 文案 "device NOT RUN" stale 需更新（Q46）。
- 旧合同/SHA/waiver 不变（AB2a/Probe-A/B8）。

### 2.6 oracle/interpret
- M8N oracle 为独立标量 f32 两步舍入（`m8n.py`）；`graph_compiler.interpret()` 需覆盖新 op（两步 rn，无 FMA）；精度契约：f32 bit-exact（M8N）vs f16 atol/rtol（Route A/Path C）必须声明、不混用。

### 2.7 测试
- 合并 M8N 16 项 + W2/W3/W4a 测试入 QA（`run_local_tests.py` 26→30）；负例：几何 mismatch、node swap、dup/missing node、tma rows、u32 count、buffer size、SHA tamper、comment edit、dispatch=8 拒绝、`--no-waiver` FAIL 18。
- 设备：仅 M8N 固定几何，持锁/timeout/boot_id/cleanup/FROZEN；单窗。

### 2.8 文档/SDK/计数
- 同步 notes（m8n/w2/w3/w4a/ledger/gaps）、toolchain-status、roadmap、final-report、sdk/xmnpu；计数 `tools/xmnpu_doc_counts.py`；不改 Gate M2 口径（仍 PARTIAL）。

## 3. 风险与安全

- f00/f10/C box>1/B 窗口/dispatch 语义未解码：M8N 以 dispatch=1 + box1 A/C + box8 B 规避，不依赖未解码字段；但泛化到其它几何/role 仍阻塞；不得把 M8N PASS 外推为通用 GEMM。
- K≥8177/split-K：仅 K=8 静态展开；K>8 或 split-K 无证据，需新 ELF/合同/探针，不在首版。
- N 对齐/OC：N=512 固定；非 512 需新几何/窗口。
- 非方窗/批/多 tile：不支持。
- 性能/内存：无受控 A/B；M8N 8 节点 plan 3607B/ELF 3160B、8×launch；性能未宣称；Gate M2 性能仍 PARTIAL。
- 设备单窗前必须：离线 interpret/guard 0 ERROR、preflight PASS、runner SHA 窗前持锁重测（Q45 G1）、boot_id 钉扎、`.devlock`、timeout 30、单次无重试、cleanup、FROZEN on fail。
- 与 Route A：默认 Route A (f16 conv)；M8N opt-in 仅 f32 固定几何；IR/lowering 分支分离，conv 路径不动；不改变验收口径。

## 4. 阶段计划

- **M1（0.5–1 天，主机）**：合并 guard 合同 + M8N 测试入 QA + p3[1] 等值校验 + waiver 文案更新。owner：iceman/qwen（离线）；写范围 `tools/xmnpu_guard.py`、`tools/test_xmnpu_p2_tma_probe_m8n.py`、`artifacts/xmnpu/qa/run_local_tests.py`、notes。验收：guard PASS、QA 30/30、preflight PASS。
- **M2（1–2 天，主机）**：IR op `gemm_f32_m8k8_ab2b` + interpret oracle + lowering 发 M8N 布局 + CLI opt-in + 诊断。owner：iceman（集成）+ qwen（测试）。验收：离线 interpret bit-exact vs oracle；guard/preflight PASS；conv 路径 SHA 不变。
- **M3（可选，设备）**：M8N 固定几何单窗（复用 runner，持锁/timeout/boot_id/cleanup）。owner：ds（探针）+ lead 批准；前置建议先完成 Route A flatten/batch 真机以避免设备窗冲突。验收：16384/16384 bit-exact、health ok、cleanup ok。不宣称 M2。
- **M4（文档/SDK）**：同步入册 + 计数校准。owner：qwen/lead。
- 第一步最小改动：合并 guard 合同（M1），可独立提交/验收、不触设备。

## 5. 开放问题/需 lead 用户决策

1. 是否接受 M8N 固定几何（M=8,K=8,N=512 f32）作为生产路径（opt-in）而非仅探针？
2. 是否继续投入 AB2b 通用化，或等 f00/f10/C box>1 权威样本？
3. 是否先完成 Route A flatten/batch 真机与性能 A/B 再开 M8N 设备窗？
4. f00/f10 权威样本 vs C box>1 样本优先级？
5. M8N opt-in 是否足够，还是需要通用 f32 GEMM 才能支撑 v1.0（≥15 真机）？
6. 是否接受 waived=18（7 个 sync4）进入生产 guard（non-waivable 错误码不变）？

## 6. 引用

- `notes/xmnpu-p2-ab2b-m8n.md`、`…-review.md`、`…-m8k8-design.md`；`notes/xmnpu-p2-ab2b-compiler-production-gaps.md`（Q47）；`notes/xmnpu-p2-ab2b-production-gap-refresh.md`（Q56）；`notes/xmnpu-p2-tma-production-gap.md`；`notes/xmnpu-p2-tma-field-hypotheses.md`（Q55，`4be3a1f` 未入 main）；`notes/xmnpu-general-compiler-roadmap.md` §0/§2（M2）。
- `tools/xmnpu_p2_tma_probe_m8n.py`、`…_run.py`；`tools/xmnpu_guard.py:7835/7841/8058/8064/12384-12825/742/10276-10283`；`tools/xmnpu_graph_compiler.py:233-273,555-566,1224-1234`；`tools/xmnpu_lowering.py:7318`；`tools/xmnpu_convgen.py:1365`；`tools/xmnpu_tilegen.py:66-72`；`tools/xmnpu_tileir.py:28,573-592`；`tools/npu/src/xmnpu_kgraph_run.cpp:851-878,1544-1553`。
- 分支：`ds/p2-ab2b-m8n @ 283e60f`（M8N 实现）；main `6a118e5`（R126）；Q55 `4be3a1f`（未入 main）；Q66 `49472da`（未入 main）。
