# xmnpu int8 P1-d 现状总结（task-89，kc-conv2，2026-12-22 18:25 更新）

> 供 kc-ir 与后续接手：已完成离线原型/真机证据/生产集成待办/未真机清单/已知限制。
> 结论口径：**Exact-First**（u8×s8 整数精确累加 → int32 → f64/DD requant），
> golden = ONNX 1.24 ReferenceEvaluator（models/README.md 确认；ORT CPU 有 int16 饱和
> bug，不能当 golden；QLinearAdd 另见 §10 的 ORT 探针 3/786,432 差异）。
> 所有真机操作仅 v_480 一次单节点窗口（lead 15:55 批准，单次、持锁、timeout 20s）。
>
> **lead 17:58 裁决更新（kc-ir 标注）**：QDQ quant 生产口径采用 **(b) 严格 DD 除法**
> （需新 DD quant 内核，待实现）；当前 (a) 两项倒数乘近似仅作离线原型，**不得计入验收
> PASS**。QGAP 折叠 r32 配方在当前 mobile 节点参数下对任意 u8 输入精确，泛化参数需校验。

## 1. 总览

| 算子/路径 | 离线原型 | 本地逐字节 | 真机 | 关键文件/notes |
|---|---|---|---|---|
| QConv（exactconv 分块 → merge → DD requant） | `tools/xmnpu_int8_device.py`（Stage-1）+ `xmnpu_int8_kernels.py` + `xmnpu_int8_plan.py` | DD 两模型 0 mismatch（mobile 8,667,112；shuffle 1,950,200） | **v_480 单节点链 PASS** | lowering §6–§7.3；test 12/12 |
| QLinearAdd（12 层） | `tools/xmnpu_int8_qadd.py` + `test_xmnpu_int8_qadd.py` 6/6 | DD 穷举 12×65,536 对 0；实际模型 DD 0 | 未真机 | lowering §10 |
| QLinearMatMul（final） | `tools/xmnpu_int8_qmm.py` + `test_xmnpu_int8_qmm.py` 5/5 | mobile 336 / shuffle 270 切片节点，0 mismatch | 未真机 | lowering §11.3, §11.8 |
| QGAP（mobile） | `tools/xmnpu_int8_qgap.py` + `test_xmnpu_int8_qgap.py` 5/5 | 4 节点切片 0 mismatch；当前节点任意 u8 输入精确（S∈[0,12495] 穷举 0 mismatch），泛化参数需校验 | 未真机 | lowering §11.1, §11.9 |
| QDQ（19 quant + 36 dequant） | `tools/xmnpu_int8_qdq.py` + `test_xmnpu_int8_qdq.py` 6/6 | dequant 933,392 元素 0 mismatch；**quant 当前 2 项倒数近似仅离线（1,120,576 元素实际输入 0 mismatch，真实 scale 有可观测反例），严格 DD 除法版已离线实现（见下行/§2.7）**，近似版不得计入验收 PASS；生产化 175 节点 | 未真机 | lowering §11.2, §12 |
| 严格 DD quant（可选/后置） | `tools/xmnpu_int8_quant_dd.py` + `test_xmnpu_int8_quant_dd.py` 全 PASS | 2 模型 19 quant 节点 1,120,576 元素 0；near-half±256ulp+随机 7,662,000 0；独立 ELF 3,776 B sha 35ad9ba5… | 未真机（待 guard2 登记） | lowering §12.4 |
| Shuffle 布局（13 块） | 数值/节点估计（survey） | copy2d 3,416 节点、0 mismatch | 未实现 plan 原型 | lowering §11.4 |
| ReduceMean | 数值/节点估计（survey） | 147 节点+1 kernel；`/49` 真 f32 除法 0（乘倒数 64、f64 mean 114） | 未实现 plan 原型 | lowering §11.5 |
| MaxPool u8 | 数值/节点估计（survey） | 17 节点+1 gather kernel，0 mismatch | 未实现 plan 原型 | lowering §11.6 |

节点估计合计（非 QConv naive）：**4,903**（QMM 672+540 已按 merge 每 OC 块 nk 次修正；
Shuffle 3,416、ReduceMean 147、MaxPool 17、QGAP 4、QDQ 107 core）。详见 lowering §11.7。

## 2. 已完成离线证据

### 2.1 Stage-1 通用 QConv（device.py / kernels.py / plan.py）
- 分解：im2col/pad（x_zp）→ exactconv 分块（OC chunk、C 分块、每 partial
  |acc|≤C*255*127 保证 exact int32→f32 前 <2^24）→ f32→s32 exact → int32 wrap 累加
  → DD requant（r32=f32(xs*ws/ys)，R=partial*r32+yzp，magic-round RNE，clamp 0..255）。
- `tests/test_xmnpu_int8_device.py` **12/12 PASS**；末端模拟：mobile DD 0 mismatch
  （输出 sha 08e522ed…）、shuffle DD 0（3f13694c…）；DD 压力 50k×8 × u8/i8 0；
  f32 单次 requant 失配 mobile 345,071/50 层，证明不能用 f32。
- 新内核（手写汇编，固定 ABI）：`tools/xmnpu_int8_kernels.py`
  `Int8MergeS32Kernel`（127 words）、`Int8DdRequantU8Kernel`（358 words，DD 用
  Dekker SPLIT=4097 two_prod/two_sum，magic 12582912.0，a_hi 16-bit 拆分；
  2^31 邻域饱和用 flags 处理）；模块名 `int8_kernels.mida`，ELF
  `artifacts/xmnpu/kernels/int8_kernels.elf` **5768 B sha256 1e69227d7b402b272fd4f4a1399737826e2b71edcb22f86e8b64ac3718ec3e71**
  （128B 对齐尾 NOP）。kc-guard2 已登记 builder provenance（notes/xmnpu-guard.md §9.39）。
- exactconv 现有 ELF：`artifacts/xmnpu/kernels/exactconv_int8.elf` 325,192 B sha256
  bf2b16917ba24db4814c28afa5ed1d5555d93a7d0195e4429817f1f050b1bac1（37 specs，
  module_name `exactconv_int8_kernel.mida`，§9.37 已登记/waiver）。

### 2.2 真机 v_480 单节点链（15:59:20，PASS）
- 链：`n0 exactconv_int8`（v_477 quantized input 32ch 112×112 u8 → 16ch 1×1 conv 整数）
  → `n1 Int8MergeS32Kernel`（f32→s32）→ `n2 Int8DdRequantU8Kernel`（yzp=119）。
- plan `051755d3ccef0f0d0c8bb917a19498a6e3c45a5f6bf6e412a0692ed5d08b211b`
  （1137 B）；bundle manifest 见证据目录；preflight strict PASS errors=0 changed?
  （errors=0, waived=3411、plan sha 一致、template policy PASS）。
- 真机结果：3 节点 mida*→0、instantiate **0.821 ms**、输出 200,704 B ndiff=0
  sha256 `76572381a72e3c9cbfe73c0b59a5fa78e1ef7fe600a466e577be3401d3788e3b`
  == golden；before/after 同 boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、
  uid=0、无重启；evidence `/tmp/kc_conv2_int8/v480_device_evidence_20261222_155920/`。

### 2.3 QLinearAdd（§10）
- 12 层（mobile 11 + shuffle 1）：ins=[A,A_scale,A_zp,B,B_scale,B_zp,C_scale,C_zp]，
  常数/激活逐个查表；golden=ref f64 公式 `clip(rint((A-a_zp)*a_s/c_s + (B-b_zp)*b_s/c_s + c_zp))`。
- `tools/xmnpu_int8_qadd.py`：DD 配方（diff + two_prod/two_sum + DD 除法
  `dd_div_round`[有界反例] + f64 rint 模拟，magic_round 路径），12 层×65,536 对穷举
  **0 mismatch**；实际数据 218,384 元素 0。ORT CPU vs ref 3/786,432；f32-mid 6/786,432
  （所以 ORT 与 f32-mid 都非 bitwise golden）。节点估计 **57**（zero_init 39）。
  首测建议 `v_339`（1 个 DD slice，已离线验证）；**尚未申请/未真机**。
- 工具：`tools/test_xmnpu_int8_qadd.py` 6/6 PASS；语义参考
  `tools/xmnpu_onnx_int8.py:_exec_node`。

### 2.4 QLinearMatMul（§11.3/§11.8）
- mobile K=1280 OC=1000 per-OC ws；shuffle K=1024 OC=1000 scalar ws；cs 全 1。
- 分解：per-OC r32 的 exactconv（C 分块 16/32/64/128/256，OC 分块 [512,256,128,64,32,8]）
  → int32 合并（现有 `Int8MergeS32Kernel`：**每个 OC 块 nk 次 merge**，首个
  `merge(p0, z_s32)` 完成 f32→s32）→ DD requant（r32 标量或按列广播）→ u8。
- 切片原型（A/B/r32 预固化 input，行 0 为真实向量、补齐到 R 行）：
  mobile **336 节点**（exact 165+merge 165+dd 6），output sha256
  `eb617ca1ff1e435f2e2870d36e5e8300fe343481427a1b1adb00c64004a99265` == golden；
  shuffle **270**（132+132+6），sha256
  `e0eb13850967f80f2e0610325ad6bf14d690a7d2bc2be2a665043d36a46798d7` == golden；
  0 mismatch（test 5/5 PASS）。整网络估计 **672 / 540** 节点（含 A zero/copy 330/264
  与 trim 6/6）。

### 2.5 QGAP（§11.1/§11.9）
- 精确配方：S[c]=Σ_{49}(x-x_zp) 用 exactconv 实现（A=[x||x_zp] Ck=98，B=前 49 行 +1
  / 后 49 行 -1，C=1280、OC=8、R=64、20 blocks，p_f32=(1280,8) 整数）→ merge s32 →
  DD r32=f32(xs/(49*ys)) 标量（mobile r32=0.02512772, yzp=0）→ trim copy2d
  每第 8 字节（rows=1280,copy=1,src_row=8,dst_row=1）。
- 切片 4 节点，output sha
  `454a9f21165ae366c327fbd4c9f58427978111661ca6f91c9372d6dcd2fcfe8` == golden；
  test 5/5 PASS；输出 1280 B。
- **任意输入精确性（kc-ir 复核）**：当前节点参数（xs=0.0235294122248888,
  ys=0.019110053777694702, xzp=yzp=0, N=49）下，S 的全部可能取值 S∈[0,12495]
  对 f64 golden 公式穷举 **0/12,496 mismatch**（最近半整数距 2.18e-5），即对任意 u8
  输入逐位精确；**换 N/xzp/scale 的泛化无保证**，生产化须加参数校验/穷举检查或改为
  完整 DD 配方（two_term xs、1/N、1/ys + DD add yzp）。

### 2.6 QDQ（§11.2/§12）
- 19 quant（mobile 1 + shuffle 18）、36 dequant（2 + 34）；输入输出物理字节序相同
  （NHWC/NC），无需 layout。
- quant 每节点 2 个核心节点：`elem_affine(ka=f32(1/scale) 高项, kb=残差项, bias=zp,
  lo=0, hi=255)` → `quant_u8(quant.elf)`（GC length 约定 arg=ptr/ptr/u64:N；
  sparse 4B lane 写 1B）。实际 19 节点/1,120,576 元素 **0 mismatch**。
- dequant 每节点 2~3 核心节点：`dense_u8_f32(dense_cvt.elf)` → zp≠0 时
  `elem_affine(ka=1,kb=0,bias=-zp)` → `elem_affine(ka=scale,kb=0)`。融合单步失败
  （v_output 869/892/1000 mismatch），两步 **0 mismatch**（933,392 元素）。
- 动态 Elem ELF：41 个唯一配置经既有 `xmnpu_kernels_elem` 生成
  `elem_f672a4ca.elf`（68,264 B sha256 a841517c…），本地
  `xmnpu_guard.elem_builder_provenance` 动态 builder byte-exact replay PASS。
- 聚合切片 plan：**112 core nodes**（quant 38 + dequant 74）、168 bufs、55 input
  files（5,435,904 B）、57 edges；本地 6/6 PASS；输出 mobile v_output sha 08e522ed…
 与 shuffle 3f13694c… 均等于 golden。生产化 trim copy2d 估计 +63（row u16 上限
  65535 需分段）→ 合计 **175 节点**。
- **lead 17:58 裁决（kc-ir 标注）**：生产口径采用 **(b) 严格 DD 除法**，需新 DD
  quant 内核（**已离线实现，见 §2.7 / lowering §12.4**）；当前 quant 的 2 项倒数乘 `elem_affine(ih/il,zp,clamp)` 仅
  离线原型、**不得计入验收 PASS**（`notes/xmnpu-int8-lowering.md` §12.3 以本裁决为准）。
  kc-ir 在真实节点 scale 上找到输出可观测反例：shuffle `v_409_quantized`
  （scale=0.02388361655175686, zp=0, x=0.035825423896312714）golden `f32(x/scale)=1.5`
  → RNE=2，当前原型=1；mobile `v_input_quantized`（scale=0.01865844801068306,
  zp=114, x=-0.5131072998046875）golden=87，当前原型=86。

### 2.7 严格 DD quant 内核（lead 17:45 可选/后置；已离线实现）
- `tools/xmnpu_int8_quant_dd.py`：独立模块 `int8_quant_dd.mida` / kernel
  `Int8QuantDdU8Kernel` / ELF `int8_quant_dd.elf`（290 words，**3,776 B**，sha256
  `35ad9ba5e9e0eb0cdef65abdf7e92e1b1ae4db64b2d3f6bac4d5bb0622fc9073`）。语义严格
  `rint(f32(x/scale)) + zp` 再 clip（DD 2 项倒数乘积 + DD 加 + magic RNE）。
  ABI：512-lane dense；TMA x f32 fmt3、zp 常量 f32 fmt3 replicated、C u8 fmt1；
  inline u32 6=ih bits、7=il bits、8=0；`block=512 dispatch=n_blocks traversal=0 shared=0x20000`。
- 验证（`test_xmnpu_int8_quant_dd.py` PASS）：真实 19 quant 节点 **1,120,576 元素
  0 mismatch**；kc-ir 两反例已修正（shuffle→2、mobile→87）；ties（RNE）全对；
  near-half ±256 ulp + 随机 19 scales 共 **7,662,000 元素 0 mismatch**。
- 单层切片（`build_slice`）：mobile `v_input_quantized` n=150,528/294 blocks
  （golden sha 51c86f9b…）；shuffle `v_409_quantized` n=90,944/178 blocks
  （26a16286…）；离线 0 mismatch；plan 见
  `/tmp/kc_conv2_int8/quant_dd_slice/{mobile,shuffle}/plan.xkg`（未 push 设备）。
- guard：standalone strict 仅报既有 policy 类别（`d4c/06` control form、stock suffix
  `d60` sync 变体），与 `int8_kernels.elf` 登记前同类；需 kc-guard2 登记新 ELF
  builder/provenance 与模板（未改 guard/prod GC）。**未触设备**。
- 验收口径（lead 18:28）：作为可选/后置内核，**不计入验收 PASS，直到真机验证**；
  测试命令：`tools/mlvenv/bin/python tools/test_xmnpu_int8_quant_dd.py`。
- 固定仓库工件（18:34）：`artifacts/xmnpu/kernels/int8_quant_dd.elf`；
  切片 plan `artifacts/xmnpu/int8/quant_dd_slice/{mobile,shuffle}/plan.xkg`
  （sha256 59ba1761… / c4c83c7e…）；清单 `artifacts/xmnpu/int8/quant_dd_slice/manifest.json`。
  本轮按 kc-guard2 口径暂不登记 guard，待 lead 立项后再走固定 SHA+builder provenance。

## 3. Shuffle / ReduceMean / MaxPool（已设计并数值验证，未实现 plan 原型）
依据 `tools/xmnpu_int8_survey.py` + `test_xmnpu_int8_survey.py`（8/8 PASS）与 lowering §11.4–11.6。

- **Shuffle 布局**（13 块 concatenate 2 路→reshape→transpose→reshape→split）：
  每块 `2B+4` 个 copy2d 节点（B=58/116/232 → 120/236/468），合计 **3,416**；
  survey 对 13 块真实物理输出 vs golden 0 mismatch（`B` 用 f32 元素计、字节为 4B）。
  未实现：需要把 copy2d 链（含 2B 交织，用 f16 视角拆 2 字节）落成 plan 并验证；
  注意布局在 quant 之前（f32）进行，需还原 seq（concat(2 路)→reshape→transpose→
  reshape）后与 golden 的 f32 布局一致。
- **ReduceMean**（shuffle v_611 `[1,1024,7,7]` f32 axes[2,3]→`[1,1024]`）：
  节点估计 **147**（每通道 slice 2 copy2d → 49 个 f32→`/49` 逐项加：48 个 add +
  1 个除法/最终 op；新内核需要 1 个精确 f32 除法（现有 602 只有 mul/add，
  可用 DD 除法或复用 dd_div 逻辑））+ 现有 op 147。语义：**必须真 f32 除法 `/49`**
  （seqdiv 0 mismatch；seqmul 倒数 64 mismatch；f64 mean 114 mismatch）。
  估计新内核 1 个（或复用现有除法若存在）。未实现 plan 原型。
- **MaxPool u8**（shuffle v_342 3x3 pad1 stride2，24ch，112→56）：
  估计 **17 节点**（gather/窗口拷贝 + max 归约；`maxpool_u8` 现有语义已对 golden 0），
  需 1 个 gather 内核（现有 `gatherUint8TmaSt` 类似）+ 现有 reduce/max 组合或
  新 maxpool kernel；节点估计 17。未实现 plan 原型。

## 4. 生产集成待办（未动生产 GC/lowering/semantic IR）
1. **GC compile/interpret 接入**：`tools/xmnpu_graph_compiler.py` 的 int8 分支
   （目前 raise `E_INT8_COMPILE_NOTIMPL`，`_int8_compile_node`）需要把上述 exactconv/
   merge/dd/qadd/qgap/qdq/qmm 配方生成节点；`xmnpu_int8_ops.py` OPS 与 interpret
   走 EO.reference_exact + 新内核模拟；`xmnpu_onnx_int8.py` 语义前端已可生成 IR
   （`xmnpu_onnx_importer` / `_exec_node` / `_ref_qconv` 已对齐 ReferenceEvaluator）。
   需要 kc-ir 解冻/接口对齐后再落盘；本会话按 lead 要求**不修改**。
2. **guard/preflight**：`int8_kernels.elf` provenance 已登记（§9.39）；`exactconv_int8.elf`
   §9.37/§9.38 已登记；动态 `elem_<8hex>.elf` 走既有 elem builder provenance
   （已验证）；生产化后需对引用 `exactconv_int8.elf` 与 `int8_kernels.elf` 的
   int8 plan 做 preflight 回归，并将 QAdd/QMM/QGAP/QDQ 切片方案纳入 guard 审核范围
   （新的 fixed-name ELF 若引入需 kc-guard2 登记）。
3. **e2e materialization/bundle**：新 plan 需要 `xmnpu_e2e_model.py` 的 ELF
   materialize（`EXACT_OPS`/int8 kernels 已在 `xmnpu_guard`/bundle 体系中有提及，
   生产接入时确认 materialize 与 `export_runtime_bundle` 包含 `int8_kernels.elf`）。
4. **节点/常量预算优化**：QMM r32/p_f32/bias 常量目前 replicated（避免未验证的
   TMA broadcast P1 pitch=0）；待单节点真机验证 broadcast descriptor 后再切换
   （常量字节数可降 ~2 个数量级）。QAdd 每层 DD 8 个 slice 可考虑共享 partial。
5. **新内核/新 op 缺口**：ReduceMean 精确 `/49` f32 除法；MaxPool gather_u8；
   Shuffle 2-byte 交织布局 copy2d 链；QAdd 可选严格 DD 除法在 quant 路径的复用；
   `int8_quant_dd.elf` builder/provenance 登记与 plan 生产接入（严格 DD quant）；
   QConv 的 group>1 / stride>1 / depthwise 在 int8 生产路径中的展开（Stage-1
   已按 per-OC 展开并验证两个模型的全部 52/56 qconv，但生产 parser 需调用）。
6. **接口/文档**：`notes/xmnpu-int8-p1d-design.md` 与 `notes/xmnpu-int8-p1d-skeleton.md`
   由 kc-ir 维护；本文件 §12 为实际落地数值与节点清单。生产落地需回填 task-89
   进度与 m1 int8 报告（`m1_mobilenetv2_int8`/`m1_shufflenetv2_int8`）。

## 5. 未真机清单（截至 17:50）
- 已真机：仅 v_480 单节点链（exactconv→merge→dd，PASS，15:59）。
- 未真机：QAdd 任一层（建议 v_339 单层 DD，计划单节点窗口但**未申请**）；
  QMM 切片（mobile/shuffle）；QGAP 切片（4 节点）；QDQ 任一层；严格 DD quant 单层
  （quant_dd 切片已备）；Shuffle 布局链；
  ReduceMean/MaxPool；整模型 int8（mobile/shuffle）。所有新真机窗口需 lead 批准。

## 6. 已知限制与风险
1. **DD 舍入近似**：`Int8DdRequantU8Kernel` 在真实/随机数据上 0 mismatch
   （v_480 200,704 元素、两模型 8,667,112 / 1,950,200），但构造的 near-half
   （R=f32(0.5) 边界）会出现 tie 翻转（Stage-1 合成例 5/2000）；严格等价需
   DDD（三 double，~2× 指令与寄存器）或 tie 修正标志（约 +30 指令，寄存器压力大）。
   当前交付按“真实模型 bitwise 0 mismatch + 记录风险”处理。
2. **QDQ quant 除法近似（lead 17:58 裁决：生产必须严格 DD 除法）**：quant 原型用
   `elem_affine(ka=1/scale 高位+残差项, bias=zp)` 两项近似 f32 除法；实际模型
   1,120,576 元素 0 mismatch；构造 near-half `(k+0.5)*scale` 9.5M 中 53,564
   （0.56%）tie 翻转（`[-1,1]` 小范围 1/9.5M）；kc-ir 在真实节点 scale 上发现
   输出可观测反例：shuffle `v_409_quantized` x=0.035825423896312714 → golden=2、
   原型=1；mobile `v_input_quantized` x=-0.5131072998046875 → golden=87、原型=86。
   **因此生产口径为 (b) 严格 DD 除法；严格 DD quant 内核已离线实现并验证（§2.7），
   但尚未登记 guard/真机/生产接入；lead 17:45 已定“DD 除法作为严格模式后置/可选
   项，不进本轮交付”；当前近似版仅离线原型、不得计入验收 PASS/不得称逐位一致。**
   风险已在 §12.3、§11.9 与本节明确标注。
3. **ORT vs ReferenceEvaluator**：golden 是 ReferenceEvaluator；ORT 1.32 CPU
   QLinearAdd 与 ref 在穷举中有 3/786,432 差异（int16 饱和 bug），不能拿 ORT 输出
   做 bitwise golden。
4. **TMA broadcast 未验证**：所有切片用 replicated 常量，P1 pitch=0 broadcast
   未真机验证；切换前需单节点探针。
5. **布局/数值顺序**：ReduceMean 必须按 numpy f32 顺序 + 真除法；Shuffle layout
   必须在 f32 量化前且按字面顺序；dequant 不能融合 bias 单步（v_output 869/892
   mismatch），必须两步。
6. **exactconv 边界**：单 spec C≤1024、OC∈{8,16,32,64,128,256,512} 且整除 512、
   R*C≤8192、B row≤8192、C 分块保证 |sum|≤2^24；两模型当前层均满足，
   任意 OC/stride/group 的新模型需在分解器里处理（Stage-1 已实现 OC 补齐/分块）。
7. **规模与超时**：完整 int8 模型节点量大（QMM 672/540、QDQ 175、Shuffle 3,416），
   plan 长度/instantiate 时间需在设备前评估；当前仅单节点验证过 0.821 ms
   instantiate。
8. **guard/生产解冻依赖**：生产编译接入需 kc-ir 解冻与 lead 放行；未改
   `xmnpu_graph_compiler.py` 等共享文件，避免与 kc-ir/kc-guard 冲突。

## 7. 复现命令（全部本地；设备命令仅 v_480 历史证据）
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_int8_device.py      # 12/12
tools/mlvenv/bin/python tools/test_xmnpu_int8_qadd.py        # 6/6
tools/mlvenv/bin/python tools/test_xmnpu_int8_survey.py      # 8/8
tools/mlvenv/bin/python tools/test_xmnpu_int8_qmm.py         # 5/5
tools/mlvenv/bin/python tools/test_xmnpu_int8_qgap.py        # 5/5
tools/mlvenv/bin/python tools/test_xmnpu_int8_qdq.py         # 6/6
tools/mlvenv/bin/python tools/test_xmnpu_int8_quant_dd.py    # 严格 DD quant
# v_480 切片生成（离线）：
tools/mlvenv/bin/python tools/xmnpu_int8_plan.py build-v480 --bundle-dir /tmp/kc_conv2_int8/v480_bundle
# 真机（历史，单次、lead 已批准，勿重复运行）：
tools/mlvenv/bin/python tools/test_xmnpu_int8_slice.py --device
```
参考：`notes/xmnpu-int8-lowering.md` §6–§12（完整数值/清单）、
`notes/xmnpu-guard.md` §9.37–§9.39、`tools/xmnpu_int8_*.py`。

*（本文件为 task-89 离线阶段状态快照；后续生产集成或真机验证后更新。）*
