# xmnpu int8 P1-d 现状总结（task-89，kc-conv2，2026-12-22 19:40 更新）

> 供 kc-ir 与后续接手：已完成离线原型/真机证据/生产集成待办/未真机清单/已知限制。
> 结论口径：**Exact-First**（u8×s8 整数精确累加 → int32 → f64/DD requant），
> golden = ONNX 1.24 ReferenceEvaluator（models/README.md 确认；ORT CPU 有 int16 饱和
> bug，不能当 golden；QLinearAdd 另见 §10 的 ORT 探针 3/786,432 差异）。
> 所有真机操作仅 v_480 一次单节点窗口（lead 15:55 批准，单次、持锁、timeout 20s）。
>
> **lead 17:58 裁决更新（kc-ir 标注）**：QDQ quant 生产口径采用 **(b) 严格 DD 除法**；
> 严格 DD quant 内核已离线实现（`xmnpu_int8_quant_dd.py`，§2.7）并由 kc-guard2 登记
> （task-105），但**未真机**；当前 (a) 两项倒数乘近似仅作离线原型，**不得计入验收
> PASS**。QGAP 折叠 r32 配方在当前 mobile 节点参数下对任意 u8 输入精确，泛化参数需校验。
> **19:40 task-106 更新**：Shuffle / ReduceMean / MaxPool 已出 plan 原型（§8）。

## 1. 总览

| 算子/路径 | 离线原型 | 本地逐字节 | 真机 | 关键文件/notes |
|---|---|---|---|---|
| QConv（exactconv 分块 → merge → DD requant） | `tools/xmnpu_int8_device.py`（Stage-1）+ `xmnpu_int8_kernels.py` + `xmnpu_int8_plan.py` | DD 两模型 0 mismatch（mobile 8,667,112；shuffle 1,950,200） | **v_480 单节点链 PASS** | lowering §6–§7.3；test 12/12 |
| QLinearAdd（12 层） | `tools/xmnpu_int8_qadd.py` + `test_xmnpu_int8_qadd.py` 6/6 | DD 穷举 12×65,536 对 0；实际模型 DD 0 | 未真机 | lowering §10 |
| QLinearMatMul（final） | `tools/xmnpu_int8_qmm.py` + `test_xmnpu_int8_qmm.py` 5/5 | mobile 336 / shuffle 270 切片节点，0 mismatch | 未真机 | lowering §11.3, §11.8 |
| QGAP（mobile） | `tools/xmnpu_int8_qgap.py` + `test_xmnpu_int8_qgap.py` 5/5 | 4 节点切片 0 mismatch；当前节点任意 u8 输入精确（S∈[0,12495] 穷举 0 mismatch），泛化参数需校验 | 未真机 | lowering §11.1, §11.9 |
| QDQ（19 quant + 36 dequant） | `tools/xmnpu_int8_qdq.py` + `test_xmnpu_int8_qdq.py` 6/6 | dequant 933,392 元素 0 mismatch；**quant 当前 2 项倒数近似仅离线（1,120,576 元素实际输入 0 mismatch，真实 scale 有可观测反例），严格 DD 除法版已离线实现（见下行/§2.7）**，近似版不得计入验收 PASS；生产化 175 节点 | 未真机 | lowering §11.2, §12 |
| 严格 DD quant（生产口径 (b)，已登记） | `tools/xmnpu_int8_quant_dd.py` + `test_xmnpu_int8_quant_dd.py` 全 PASS；ELF `artifacts/xmnpu/kernels/int8_quant_dd.elf` | 2 模型 19 quant 节点 1,120,576 元素 0；near-half±256ulp+随机 7,662,000 0；独立 ELF 3,776 B sha 35ad9ba5…；guard2 任务 #105 登记，preflight PASS | 未真机 | lowering §12.4，guard §9.42 |
| Shuffle 布局（13 块） | `tools/xmnpu_int8_ops_proto.py` + `test_xmnpu_int8_ops_proto.py` | **3,416 节点**（2B+4/块）plan 原型；GC.interpret 与 golden 0 mismatch | 未真机 | lowering §13 |
| ReduceMean | 同上 | **160 节点** plan 原型（49 copy2d×2 + 48 add + 14 除法原语）；0/1024 | 未真机 | lowering §13 |
| MaxPool u8 | 同上 | **17 节点**（9 gather + 8 tile_max_u8）plan 原型；0/75,264 | 未真机 | lowering §13 |

节点合计（非 QConv，现有原型实测/估计）：**4,916**（QMM 672+540 已按 merge 每 OC 块
nk 次修正；Shuffle 3,416、ReduceMean 160（原 147 为新 kernel 估算，现用 14 个 tile
原语实现）、MaxPool 17、QGAP 4、QDQ 107 core）。详见 lowering §11.7、§13。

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

## 3. Shuffle / ReduceMean / MaxPool（已出 plan 原型，离线 GC.interpret 0 mismatch）
依据 `tools/xmnpu_int8_survey.py` + `test_xmnpu_int8_survey.py`（8/8 PASS）与 lowering §11.4–11.6。

- **Shuffle 布局**（13 块 concatenate 2 路→reshape→transpose→reshape→split）：
  `tools/xmnpu_int8_ops_proto.py` `build_shuffle_ir`；concat 2 copy2d + interleave
  2B copy2d + split 2 copy2d = `2B+4` 节点/块（B=58/116/232 → 120×3/236×7/468×3），
  合计 **3,416 节点**；GC.compile_graph/interpret 后 `sh` 对 golden reshape2 f32
  0 mismatch、split 两半对 sh 前半/后半通道 0 mismatch。注：split 输出是交织后
  通道的半切，不等于 concat 的两输入；模型里 split 输入是 quantized u8，本原型
  只做到 f32 reshape2/split（quant 节点按 QDQ 方案）。
- **ReduceMean**（shuffle v_611 `[1,1024,7,7]` f32 axes[2,3]→`[1,1024]`）：
  `build_reduce_ir`；49 平面 copy2d（copy=1024 由 GC 拆 2 段 = 98 节点）+ 48 个
  `tile_add_f32` 顺序累加 + 14 个 `tile_{mul,sub,add}_f32` 精确 `/49`（simple2
  recipe，无 FMA 依赖）= **160 节点**；结果 0/1024 mismatch。语义：**必须真 f32
  除法 `/49`**（seqdiv 0；乘倒数 64；f64 mean 114）。输入/常量为 plan `in` 文件
  （原型）；生产需 GC 固化常量。
- **MaxPool u8**（shuffle v_342 3x3 pad1 stride2，24ch，112→56）：
  `build_maxpool_ir`；**17 节点 = 9 gather（K=56≤64，inner=24，D=224，outer=55/56，
  dst_off=1344，src_off=2688/0）+ 8 个 `tile_max_u8`**；无 pad buffer、无新 ELF；
  padding 幂等技巧（左 pad 用 idx=0 由相邻 tap 覆盖、上 pad 输出 row0 保持零输入）；
  输出 0/75,264 mismatch；subbuf offsets 16B 对齐。
- 原型计划/输入落在 `/tmp/kc_conv2_int8/ops_proto/{shuffle_layout,reduce_mean_f32,maxpool_u8}/`；
  尚未跑 guard/preflight/真机（原型 plan 的 `in` 文件形态生产化前需 kc-ir 集成与
  kc-guard2 审核）。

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
5. **新内核/新 op 缺口**：ReduceMean 精确 `/49` f32 除法（原型用 14 个现有 tile
   原语替代，生产中可保留或换 DD 内核）；MaxPool gather_u8 与 Shuffle 2-byte
   交织 copy2d 链（原型已用现有 ELF 组合验证，生产需 GC 节点生成）；
   QAdd 可选严格 DD 除法在 quant 路径的复用；
   `int8_quant_dd.elf` 生产接入（guard2 登记与 preflight 已完成，待 GC/lead 放行）；
   QConv 的 group>1 / stride>1 / depthwise 在 int8 生产路径中的展开（Stage-1
   已按 per-OC 展开并验证两个模型的全部 52/56 qconv，但生产 parser 需调用）。
6. **接口/文档**：`notes/xmnpu-int8-p1d-design.md` 与 `notes/xmnpu-int8-p1d-skeleton.md`
   由 kc-ir 维护；本文件 §12 为实际落地数值与节点清单。生产落地需回填 task-89
   进度与 m1 int8 报告（`m1_mobilenetv2_int8`/`m1_shufflenetv2_int8`）。

## 5. 未真机清单（截至 19:40）
- 已真机：仅 v_480 单节点链（exactconv→merge→dd，PASS，15:59）。
- 未真机：QAdd 任一层（建议 v_339 单层 DD，计划单节点窗口但**未申请**）；
  QMM 切片（mobile/shuffle）；QGAP 切片（4 节点）；QDQ 任一层；严格 DD quant 单层
  （quant_dd 切片已备、guard2 登记/#105 preflight PASS）；Shuffle 布局链（3,416 节点 plan 原型）；
  ReduceMean（160 节点）/MaxPool（17 节点）plan 原型；整模型 int8（mobile/shuffle）。
  所有新真机窗口需 lead 批准。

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
tools/mlvenv/bin/python tools/test_xmnpu_int8_ops_proto.py    # task-106 shuffle/reduce/maxpool
# v_480 切片生成（离线）：
tools/mlvenv/bin/python tools/xmnpu_int8_plan.py build-v480 --bundle-dir /tmp/kc_conv2_int8/v480_bundle
# 真机（历史，单次、lead 已批准，勿重复运行）：
tools/mlvenv/bin/python tools/test_xmnpu_int8_slice.py --device
```
参考：`notes/xmnpu-int8-lowering.md` §6–§13（完整数值/清单）、
`notes/xmnpu-guard.md` §9.37–§9.39、`tools/xmnpu_int8_*.py`。

## 8. task-106（19:40）：Shuffle / ReduceMean / MaxPool plan 原型

- 文件：`tools/xmnpu_int8_ops_proto.py`、`tools/test_xmnpu_int8_ops_proto.py`；仅
  使用现有已验证 ELF（demo_add_f32_copy/add/mul/sub.elf、demo_add_u8_max.elf、
  elf30_gatherFloat.elf），不改 GC/lowering、不新增内核。
- 结果：Shuffle 13 块/3,416 节点 0 mismatch（split 对 sh 半切 0）；ReduceMean
  160 节点 0/1024；MaxPool 17 节点 0/75,264；合计 3,593 节点。
- 计划/输入（`/tmp/kc_conv2_int8/ops_proto/`）：shuffle_layout/plan.xkg
  1,612,373 B sha256 `427fc87a9267110a511d2d3df3fad2171f9fbdf42186cd4d3a95ceaf3f2477bf`；
  reduce_mean_f32/plan.xkg 65,035 B sha256
  `8e6871c5bf58618d494d2674094a9cb6f375b1828d12d4f831ded05a9d14c783`；
  maxpool_u8/plan.xkg 6,900 B sha256
  `22d9b5390e12d84dc947d0558dd7271247073d17e7277779ea022f55afaa30fb`。
  未跑 guard/preflight/真机。
- 供 kc-ir（task-107）集成：`build_shuffle_ir` / `build_reduce_ir` / `build_maxpool_ir`
  返回 GC 原语 IR；详见 lowering §13。



## 9. task-109（20:18 准备；20:45–20:54 真机执行）：int8 最小设备探针 batch

- 文件：`artifacts/xmnpu/int8/device_probes/{run_probe.py,manifest.json,probes/qadd_v339/,
  dryrun/*.json}`；说明/哈希/命令见 `notes/xmnpu-int8-device-probe-plan.md`。
- 三探针：`quant_dd_mobile`（plan `59ba1761…` 421B，1 node，294 blocks）、
  `quant_dd_shuffle`（`c4c83c7e…` 419B，1 node，178 blocks）、`qadd_v339`（`ba213683…`
  1447B，4 nodes，147 blocks：dense_cvt×2 → elem_affine(2 项) → quant_dd）。
- 离线：本地模拟全部 0 mismatch（qadd 另 65536 全对穷举 0）；三探针预检
  `--allow-waiver --template-policy` 均 PASS（errors=0；waived 11/11/88）；
  `test_xmnpu_int8_device.py` 14/14（新增两测试覆盖探针哈希/重建/dry-run）。
- 设备执行脚本 `--device ID --lead-approved-sha256 <plan_sha>` 强制 SHA 匹配 + 先
  dry-run/preflight PASS + 前后健康（root/boot_id/uptime）+ 持锁 `.devlock` +
  timeout 20s + 单次无重试。
- **已按 lead 批准窗口执行（20:45:30 / 20:53:20 / 20:54:05，各单次），三探针全部
  PASS，详见 §10 与 `notes/xmnpu-int8-device-probe-plan.md` §5。**

## 10. 真机探针结果（task-109/112，2026-12-22 20:45–20:54，三探针 PASS）

- 窗口：lead 批准；runner sha256 `6cccfb7a…` == manifest；boot_id 始终
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a`，每次执行前后 uid=0、uptime 单调 +0.4~0.6s；
  每探针单次、无重试、持 `.devlock`、timeout 20s、无 timeout/fault；除探针文件外
  未改设备（仅写 `/data/local/tmp/fsr4_npu/xmnpu/int8probe/` 与 `/tmp`）。
- `quant_dd_shuffle`（plan `c4c83c7e…`，0.254/1.293 ms）：前 90,944 B bitwise ==
  golden（trim sha `26a16286…`，0 diff），尾部 192 B 全 0x00 = zp；首轮脚本比较 bug
  误报后**未重跑**，用 `_compare_output` 离线复核
  `pad_ok=true, trim_ndiff=0` → **PASS**（`postfix_recheck.json`）。
- `quant_dd_mobile`（plan `59ba1761…`，0.282/1.416 ms）：150,528 B，sha
  `51c86f9b…` == golden，ndiff=0，pad=0 → **PASS**。
- `qadd_v339` 4-node 整层流水线（plan `ba213683…`，0.557/1.337 ms）：75,264 B，sha
  `ca24b00c…` == golden，ndiff=0，pad=0 → **PASS**（dense_cvt×2 → elem_affine 2项 →
  quant_dd，Y 语义行为 golden）。
- 证据归档：`artifacts/xmnpu/int8/device_probes/evidence/{quant_dd_shuffle_20261222_204530,
  quant_dd_mobile_20261222_205320,qadd_v339_20261222_205405}/`（out.bin、device_run.log、
  summary.json、dryrun/；shuffle 另有 analysis.json、postfix_recheck.json）。

*（本文件为 task-89 离线阶段状态快照；后续生产集成或更多真机验证后更新。）*

## 11. task-114（2026-12-23 08:57）：语义健壮性与负例诊断补齐

- 文件：`tools/xmnpu_onnx_int8.py`、`tools/test_xmnpu_onnx_int8.py`（不改 GC/lowering/
  guard、不触设备）。type-中性别名（`_OP_ALIASES`）解释器支持；Q/DQ 标量/per-axis
  （含负 axis、严格 axis 范围）与 u8/i8 约束、scale>0、dtype 检查；lower 提前 fail-closed：
  Q/DQ、MaxPool（dilations/auto_pad/storage_order/pads/2-D kernel/u8-i8 输入）、ReduceMean
  （f32）、Reshape（allowzero、元素数）、Transpose（perm）、Concat（axis/形状）、Split
  （axis/split 总和/等分）；`_exec_node` 运行时同类 `E_INT8_RUNTIME` 检查。修复 per-axis
  scale 常量字节解析（按 dtype frombuffer）。
- 测试：`test_xmnpu_onnx_int8.py` **3/3 PASS**（mobile/shuffle golden bitwise + 负例/边界块：
  quant tie/clip/per-axis、u8 maxpool pad、别名布局链、q/dq/layout 非法路径）；所有
  `test_xmnpu_int8_*.py` PASS；QA **26/26**（38.7s）；默认 f16 路径未变。
- 剩余阻塞不变：整图 compile 仍 `E_INT8_COMPILE_NOTIMPL`（kc-ir task-107）；Shuffle/ReduceMean/
  MaxPool 仅 plan 原型（未生产化/未 guard/未真机）；TMA broadcast 未验证；DD quant 未真机。

## 12. task-107（2026-12-23 12:40）：int8 编译接入第一片（QDQ → 原生 GC 节点）

- 文件：`tools/xmnpu_onnx_int8.py`（新增 `_ir_scalar_param`、`lower_native_qdq`；
  语义 lowering 未改，`quant_u8_f32`/`dequant_u8_f32` 仍原样产出）、
  `tools/xmnpu_compile.py`（量化路由在 compile 前调用 `lower_native_qdq`，
  记录 `native_qdq_converted`；修复 `_print_human` 在 `--analyze-only` 报告无
  `plan_bytes` 时的 KeyError）、`tools/xmnpu_int8_ops.py`（拒绝消息更新为
  “only per-tensor QDQ ... compiles offline today; No fake plan is emitted”）、
  `tools/test_xmnpu_onnx_int8.py`（语义拒绝断言按实际语义节点选择）、
  `tools/test_xmnpu_p3_compat.py`（新增 QDQ 切片 opt/memplan 兼容测试，保留整图
  受控失败守卫）、新增 `tools/test_xmnpu_int8_graph_compile.py`。
- 生产化实现：per-tensor scalar f32 QDQ 在编译期降为
  `elem_affine_f32`（1/scale hi+lo 两段）+ `quant_u8/i8` + `dense_u8/i8_f32` +
  `copy2d` 60,000 行分带 trim；不新增 ELF、不改 GC/guard/lowering/IR。op 覆盖：
  mobile 69 节点中 3 个 QDQ 可转（其余 52 qconv/11 qadd/1 qgap/1 qmm/1 reshape
  仍语义 → 整图 `E_INT8_COMPILE_NOTIMPL`）；shuffle 189 节点中 52 个 QDQ 可转
  （其余 layout/maxpool/reduce/qconv/qadd/qmm 仍语义）。
- 端到端离线证据（无设备）：用 `models/prepared/mobilenetv2_int8.onnx` 的真实
  input Q 参数（scale=0.018658448, zp=114）构造 QDQ 切片；种子 20261223，
  输入 sha `ec1dd121...`，ONNX Runtime golden sha `224db80b...`；
  `compile_model(precision="f32")` → plan.xkg 4298 B，sha
  `f03565a5dcc171aaea58ab4e3e4ccd4e35fc70aa4572c8edcba3e9a7d7a029c5`，
  GC.interpret 与 golden 逐位 0 mismatch/max diff 0；`--opt` 不改 plan，
  `--memplan` 4411 B 且输出仍逐位一致；bundle 内含
  `demo_add_f32_copy.elf/demo_add_u8_copy.elf/dense_cvt.elf/elem_91b30d7b.elf/quant.elf`，
  preflight `ok=true, errors=[]`。CLI 生成 plan 返回 0；`--analyze-only` 人类输出
  返回 0 无 KeyError；整图 mobile CLI 返回 2、`E_INT8_COMPILE_NOTIMPL`、无
  Traceback、不生成 plan.xkg。
- 负例诊断：per-axis QDQ 保留语义 → `E_INT8_COMPILE_NOTIMPL`；zp dtype 错 →
  `E_DTYPE`；scale/axis 尺寸错 → `E_SHAPE_INFER`（均带 node/op 结构化诊断）。
- i8 输出 QDQ 切片（scale=0.05, zp=-5）也由 `quant_i8`/`dense_i8_f32` 编译通过，
  GC.interpret 与 ORT golden 0 mismatch；新测试共 7 用例。
- 未做/剩余：§4 的 GC 接入仍只完成 QDQ；qconv/qadd/qmm/qgap/reduce/maxpool/
  layout 语义节点未接；未触设备、未改 guard/GC/IR/lowering、未跑真机。详细设计
  与复现命令见 `notes/xmnpu-int8-lowering.md` §15。

## 13. task-107 续（2026-12-23 13:30）：int8 语义算子展开 + mobile 整图离线编译

- 文件：`tools/xmnpu_int8_ops.py`（新增 `lower_graph(ir)`：先调用
  `lower_native_qdq`，再把 `qconv_i8`/`qlinear_add_u8`/`qlinear_matmul_u8`/
  `qgap_u8`/`reshape_f32` 展开为 GC 原语；`compile_node` 仍是 per-node hook，
  保持 `E_INT8_COMPILE_NOTIMPL` 拒绝；拒绝消息保留 structured hint）、
  `tools/xmnpu_compile.py`（量化路由改调 `lower_graph`，记录
  `native_qdq_converted` / `int8_native_expanded`，XmnpuError 原样上抛）、
  `tools/xmnpu_onnx_int8.py`（`lower_native_qdq` 文档/语义 QDQ 拒绝提示更新，
  semantic lowering 行为不变）、`tools/test_xmnpu_int8_graph_compile.py`
  （新增，9 用例）、`tools/test_xmnpu_p3_compat.py`（int8 断言改为 QDQ 切片
  成功 + shuffle `E_INT8_OP_UNSUPPORTED` 受控诊断，保留无假 plan 守卫）、
  `tools/test_xmnpu_onnx_int8.py`（注释同步）、两份 int8 notes。
- 真实量化图证据（host-only）：
  - `mobilenetv2_int8.onnx` 整图 API `compile_model(precision="f32",
    default_batch=1)` → status ok；`native_qdq_converted=3`、
    `int8_native_expanded=69`、`legacy_ir.nodes=190,564`；plan 102,254,277 B，
    sha256 `54303e13822c87dd0b6e1fa557f1c5099a326f37a3cc90585076530b67c8cdca`；
    CLI 同图 `--json --out` 返回 0、plan 同 sha。
  - golden 来源：`models/golden/mobilenetv2_int8.ref.npz`（`in::input` /
    `out::output`；meta seed=0、input rule uniform[-1,1]、provider
    onnx.reference.ReferenceEvaluator/int32、opset 13→19）；输入 sha
    `ac573347…`、golden 输出 sha `08e522ed…`。GC.interpret 与 golden 逐位
    0 mismatch，输出 sha 等于 golden。
  - QDQ 切片 plan 4261 B、sha `044caf56…`（lower_graph 丢弃未引用旧常量
    输入后较 §12 的 4298 B 变短）；`--opt` 不改 plan，`--memplan` 仍逐位一致；
    bundle preflight `ok=true, errors=[]`。新测试 `9 tests OK`（23.6 s）。
  - shuffle 整图失败于 `maxpool_u8`（node `v_342_quantized`），
    `E_INT8_OP_UNSUPPORTED`（含 `supported today` hint）；CLI exit 2、JSON
    error code 同名、无 Traceback、无 plan.xkg；per-axis QDQ →
    `E_INT8_QDQ_UNSUPPORTED`；zp dtype → `E_DTYPE`；scale/axis 尺寸 →
    `E_SHAPE_INFER`。
- 覆盖/未覆盖：已覆盖 mobile 整图（QDQ/QLinearConv/QLinearAdd/QGAP/QLinearMatMul/
  Reshape）；未覆盖 transpose/concat/split/maxpool/reduce_mean 及非 per-tensor
  QDQ。未触设备/adb、未改 guard/GC/IR/lowering/proto、未真机验证。整图
  102 MB plan + 190,564 节点，真机前需 guard/lead 审核 plan/ELF/时间预算并
  持锁最小冒烟。详细设计、映射表、证据与复现命令见
  `notes/xmnpu-int8-lowering.md` §16。

## 14. task-int8-shuffle（2026-12-23 15:50）：shuffle 整图离线编译

- 文件：`tools/xmnpu_int8_ops.py`（新增 `_build_transpose` / `_build_concat`
  / `_build_split` / `_build_reduce_mean` / `_build_maxpool` 与 `_dry_expand`；
  `_merge_sub` 支持 split 的 `outs`；`compile_node` 仍是 direct semantic
  hook 的 `E_INT8_COMPILE_NOTIMPL`）、`tools/xmnpu_compile.py`（参考输出
  解码修复 `channel_pad=None`；注释同步）、`tools/xmnpu_onnx_int8.py`
  （docstring/notes 更新，语义 IR/interpret 不变）、
  `tools/test_xmnpu_int8_graph_compile.py`（shuffle 整图 API+CLI 正例、
  几何负例、per-axis CLI 守卫）、`tools/test_xmnpu_p3_compat.py`（shuffle
  在 opt/memplan 下正例 + per-axis 受控失败）、两份 int8 notes §17/§14。
- 映射（全部复用现有 GC/LO/PL 原语，无新 ELF）：reshape/transpose/concat/
  split → LO 高层 layout 节点（`layout_transpose_nhwc_nchw` /
  `layout_transpose_nchw_nhwc` / `layout_transpose` rank≤5 /
  `layout_channel_concat` / `layout_channel_split`）+ copy2d；
  maxpool_u8 → `layout_channel_pad`(C→ceil(C/16)*16) + `dense_u8_f16` +
  `maxpool_f16` + `layout_channel_slice` + `dense_f16_f32` + `quant_u8` +
  copy2d trim（仅 u8、rank4 NHWC、ceil0、dilation1、PL 接受几何）；
  reduce_mean_f32 → 49 平面 copy2d + 48 `tile_add_f32` 顺序和 + simple2
  精确 DD /49（仅 f32、NHWC、N=1、axes[2,3]、keepdims=0）。语义解释器的
  `_to_logical` 是 strided NHWC view，NumPy 对其 `np.mean` 与顺序和/49
  逐位一致（真实 v610/v611 exact，50 组随机 strided 7x7 0 neq）；contiguous
  NCHW 副本会走不同归约顺序，不在承诺范围。
- shuffle 整图证据（host-only）：`shufflenetv2_int8.onnx`（prepared sha
  `dafdc10d…`）API compile status ok；`native_qdq_converted=52`、
  `int8_native_expanded=189`；LO 节点 73,301、compile 后原生节点 81,907；
  plan **42,089,151 B**，sha256
  `40ed7d3d1346ea96a0f2c5817a335c2e0b774c512fda1c2e78a2a093d590dfdb`；
  golden `models/golden/shufflenetv2_int8.ref.npz`（实际文件名，非
  `shuffle.ref.npz`；meta seed=0、input rule uniform[-1,1]、
  ReferenceEvaluator/int32、opset 13→19）；输入 sha
  `ac57334788540116659ce7c7946950333b8d7ae7a7a1f1a43ecb3b0e3c8b3408`、
  输出 sha `3f13694c3151b054165b1d4b6e9d5d16bc0b587cde527da511e5a58bdb180cdb`；
  注入 golden 物理 NHWC 输入后 `GC.interpret` 与 golden 逐位 0 mismatch，
  中间 v_611 与语义 exact=True。CLI 同图 exit 0、plan 同 sha。
- 负例：pool ceil_mode=1 / reduce axes=[1,2] / concat axis=0 / split
  axis=2 均 `E_INT8_OP_UNSUPPORTED`（带 op 与几何线索）；per-axis QDQ
  API/CLI 仍 `E_INT8_QDQ_UNSUPPORTED`、exit 2、无 Traceback、无 plan.xkg。
- 回归：`test_xmnpu_int8_graph_compile.py` 11 tests OK（33.8 s）；
  `test_xmnpu_onnx_int8.py` 3/3；其余 `test_xmnpu_int8_*.py` rc=0；
  `test_xmnpu_p3_compat.py` 6 tests OK（73.1 s）；guard 184/184；
  preflight 65/65；QA 26/26（35.0 s）。全部 host-only，未触设备/adb，
  未改 guard/GC/IR/lowering/proto，未 commit。
- 未决/前置：shuffle plan 42 MB / 81,907 节点，真机仍需 guard/lead 审核
  plan+ELF 清单与时间/内存预算，并持设备锁最小 `timeout` 冒烟；其余
  layout/dtype/axis、非 per-tensor QDQ、ceil/dilation/channels_last 变体
  继续以 `E_INT8_*` 拒绝。详见 `notes/xmnpu-int8-lowering.md` §17。
