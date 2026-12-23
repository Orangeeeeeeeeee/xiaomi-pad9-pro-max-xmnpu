# xmnpu int8 算子 exact-first 原型与 kc-ir 接口（kc-conv2，2026-12-23）

> 范围：`tools/xmnpu_int8_ops_proto.py`、`tools/test_xmnpu_int8_ops_proto.py`、本笔记。
> 不触设备、不改 GC/lowering/compile/guard/语义层；只复用现有已验证 ELF 与 GC 原语
> （`copy2d` / `exactconv` / `tile_{add,sub,mul}_f32` / `elem_affine_f32` /
> `dense_u8_f32` / `stock_quant_f32_{u8,i8}`），不新增手写内核。
> 口径：golden = ONNX ReferenceEvaluator（`xmnpu_onnx_int8._exec_node/_ref_qconv`），
> 逐字节 0 mismatch 才算通过；QLinearAdd 另做 65,536 对穷举。

## 1. 覆盖盘点（现有原型 vs 缺口）

| 算子 | 现有 exact-first 离线原型 | 本次 GC.interpret 原语 IR | 逐位证据（离线） | 缺口 / 备注 |
|---|---|---|---|---|
| QConv `qconv_i8` | `xmnpu_int8_device.build_plan` + `xmnpu_int8_kernels`（Stage-1，含真机 v_480 单节点链） | **新增** `build_qconv_ir` | 108 层（mobile 52 + shuffle 56）8,628,312 元素 0 mismatch；replicated 与 broadcast 两种权重模式均 0 | int32 wrap 语义未建模（DD 精确和，见 §5）；仅离线，未真机/未进整图 compile |
| QLinearAdd `qlinear_add_u8` | `xmnpu_int8_qadd.dd_qadd`（DD 配方，穷举 12×65,536 对 0） | **新增** `build_qadd_ir` | 12 层（mobile 11 + shuffle 1）218,384 元素 0 mismatch；每层 65,536 对穷举 0 | 仅 per-tensor scalar scale/zp、u8→u8；未真机 |
| QLinearMatMul `qlinear_matmul_u8` | `xmnpu_int8_qmm.py` 切片（mobile 336 / shuffle 270 节点，指令级模拟 0） | 缺 GC.interpret 原语 IR 形态 | 0 mismatch | 需按 QMM 方案生成 GC IR（OC 分块 exactconv→merge→DD→拼接）；本次未做 |
| QGAP（u8 全局平均池化） | `xmnpu_int8_qgap.py` 4 节点切片（exactconv+merge+DD+trim），0 mismatch | 缺 GC.interpret 原语 IR 形态 | 当前 mobile 节点参数下 S∈[0,12495] 穷举 0 | 仅特定参数组合精确；泛化需 DD 完整路径（xs 两项、1/N、1/ys）；本次未做 |
| QDQ（QuantizeLinear/DequantizeLinear） | `xmnpu_int8_qdq.py`（dequant 0；quant 严格 DD 版 `xmnpu_int8_quant_dd.py` 0） | 缺 GC.interpret 原语 IR 形态（dequant 可直接 elem_affine；quant 严格 DD 需 `int8_quant_dd.elf`） | dequant 933,392 元素 0；严格 DD quant 1,120,576 元素 0 | 生产口径为严格 DD 除法（lead 17:58 裁决）；近似两项倒数版不得计入 PASS |
| Shuffle 布局（13 块） | `xmnpu_int8_ops_proto.py` | 已有 `build_shuffle_ir`（块检测用本地 `_find_shuffle_blocks`，容忍 reshape2→split 之间新增的 native QDQ 节点） | 13 块 3,416 节点，0 mismatch | 只做到 f32 reshape2/split 物理缓冲，quant 节点未入；split 两半≠concat 两输入（语义注意） |
| ReduceMean f32 | 同上 | 已有 `build_reduce_ir` | 160 节点，0/1024 | 仅 shuffle `v_610` [1,7,7,1024] axes [2,3] 形状/语义 |
| MaxPool u8 | 同上 | 已有 `build_maxpool_ir` | 17 节点，0/75,264 | 仅 3×3 pad1 stride2 NHWC；依赖 u8 非负 max 的幂等 padding 技巧 |
| 布局子图（concat/split/transpose/reshape） | shuffle 13 块覆盖 concat/split/interleave；transpose/reshape 在语义层为视图/别名 | 部分（13 块） | 0 | 通用 transpose/reshape/concat 任意轴未单独做 GC 原型；整图 compile 时需补 |

已真机：仅 QConv v_480 单节点链（exactconv→merge→dd，2026-12-22 15:59 PASS）。
其余全部为离线证据；本次新增 QAdd/QConv GC 原语 IR 亦仅离线（GC.interpret），
**未真机、未进入整图 compile**。

## 2. 新增原型设计

### 2.1 QLinearAdd（`build_qadd_ir`）

语义（f64 golden，`xmnpu_int8_qadd.ref_qadd`）：

```
xa = a - azp; xb = b - bzp
r  = (xa*asc + xb*bsc) / csc + czp      # f64
y  = clip(rint(r), 0, 255) -> u8
```

GC IR（每层 149 节点 = 2 dense + 38 elem_affine + 61 tile_sub + 47 tile_add + 1 stock_quant）：

1. `dense_u8_f32` 把 `qa_a`/`qa_b`（u8，尾补零到 N=ceil(n/512)*512）转 f32；
2. `elem_affine_f32` 减 zp（bias=-azp/-bzp）；
3. 每项用 Dekker `two_prod`（`tile_mul` + `elem_affine_f32` 拆高位 + `tile_sub` 误差项）
   得到 `p+e = x*sc` 精确对；
4. `dd_add_qadd` 合并两项（`two_sum` + `(al+bl)` + `two_sum`）；
5. 除以 csc：`inv = 1.0/float(F(csc))` 在宿主端拆成 `ih=F(inv)`、`il=F(inv-ih)`，
   DD 乘法按 `xmnpu_int8_qadd._dd_mul` 顺序（two_prod(ah,bh)+two_prod(ah,bl)+
   two_prod(al,bh)+al*bl 的符号零项）；
6. `dd_add_qadd` 加 czp（`qa_czp` 向量；czp==0 时用 `qa_zero`）；
7. `_DdB.rint`：magic number 12582912.0 的 RNE（与 `QA._rint_dd` 一致）；
8. `stock_quant_f32_u8(len=N, W=512, R=N/512, scale=1.0, zp=0)`：
   `SQ.quant_ref` 内部 `x*1.0 -> rint -> clip(0,255) -> u8`，完成 clip+cast。

所有 f32 指令顺序与 `xmnpu_int8_qadd.dd_qadd` 逐条一致（`two_prod/two_sum/dd_add/
dd_mul/rint`），因此 GC.interpret 与 numpy 原型逐位相同；实际模型与穷举均 0 mismatch。

### 2.2 QConv（`build_qconv_ir`）

复用 `xmnpu_int8_device.build_plan(nd, consts, metas, w_mode)` 的既有分解：
xpad/copy2d 打包 A（im2col 分块）→ `exactconv`（u8×s8→f32 部分和，TMA 8KB 窗口内，
`n_pix = n_pad`）→ 现有 f32 原语做 exact-first 合并与 requant：

1. 每个 exact chunk 一个 `exactconv` 节点（spec 来自 `dataclasses.asdict(ch.spec)`，
   B 用 `D.pack_chunk_b` 打包；replicated 或 broadcast）；
2. 同一 OC span 的 K 分块部分和用 DD 精确整数和合并（`dd_add_d`：
   `two_sum(ah,bh) -> (e+al)+bl -> quick_two_sum`，与 `D.dd_add` 顺序一致；
   首块 `(c, zero)`）；
3. 加 `B_i32`（per-OC bias+zero-point 项）：宿主端拆 `bh=f32(B)`、`bl=f32(B-bh)`
   （bl 全零时复用 `qzero`），DD 加；
4. 乘 `r32 = f32(xs*ws/ys)`：`two_prod_buf(th, r32)` + `two_prod_buf(tl, r32)` +
   `dd_add_d`（r32 与 bh/bl 一样按 span 的 `[n_pad, oc]` 行主序重复打包）；
5. DD 加 `yzp`（`qyzp` 向量；yzp==0 用 `qzero`）；
6. `_DdB.rint` magic RNE；
7. `stock_quant_f32_<out_dtype>(len=n_pad*oc, W=512, R=L/512, scale=1.0, zp=0)`；
8. `copy2d` 把 span 结果（`rows=n_pix, copy=out_copy, src_row=oc, dst_row=OC`）
   回填到输出 buffer `nd["out"]`（NHWC 物理顺序 `n_pix*OC` 字节）。

数值保证（两模型实测边界）：单 partial `|acc| <= C*255*127 < 2^24`（exactconv 设计
约束），合并后整数和 `|acc| <= 255*Σ|w|`，mobile 最大 9,112,285 < 2^24、shuffle 最大
2.6M 量级，DD 两项可精确表示；`B_i32` 最大 |2,087,564,672| 与 `|acc|` 之和仍 < 2^31
（无 int32 溢出），`B*r32` 残差远小于 1/2 个 u8 LSB（两模型 0 mismatch 的实测依据）。
shuffle 存在 13 层 `|acc+B| >= 2^24`（最大 2.15e9），f32 单精度合并会错，必须 DD；
mobile 全部 < 2^24。

## 3. kc-ir 接口说明

模块：`tools/xmnpu_int8_ops_proto.py`。输入均为"已 lower 的 legacy IR"（`ir["nodes"]`
里 op 为 `qlinear_add_u8` / `qconv_i8`），常量环境 `ce` 来自
`xmnpu_int8_device.const_env_from_ir(ir)`（或 `xmnpu_int8_survey.load_models` 的 `m["ce"]`）。
返回的 IR 直接交给 `xmnpu_graph_compiler.compile_graph(ir)` + `GC.interpret(ir, compiled)`。

### 3.1 QLinearAdd

```python
import xmnpu_int8_qadd as QA
from xmnpu_int8_ops_proto import build_qadd_ir

layers = QA.qadd_layers(ir, model=tag, ce=consts)     # 提取 qlinear_add_u8 节点
layer  = layers[0]                                    # QAddLayer
ir_q   = build_qadd_ir(layer, a_raw: bytes, b_raw: bytes, length=None)
```

- `layer`（`QA.QAddLayer`）：`out/a/b/a_scale/a_zp/b_scale/b_zp/c_scale/c_zp`（IR 名）、
  `shape`（输出物理 shape）、`n`（元素数属性）、`asc/bsc/csc`（f32 标量）、
  `azp/bzp/czp`（int）。**仅支持 per-tensor 标量** scale/zp，u8 输入、u8 输出。
- `a_raw`/`b_raw`：两个输入**物理 flat u8 buffer**（长度必须等于 `length or layer.n`，
  否则 `SystemExit`）；宿主按 `np.ascontiguousarray(arr).tobytes()` 取字节。
- `length`：可选覆盖元素数（用于 65,536 对穷举测试；默认 `layer.n`）。
- IR 输入：`qa_a`（hex，N=ceil(n/512)*512 字节，尾补零）、`qa_b`（同上）、
  `qa_zero`（N*4 字节零）、可选 `qa_czp`（N*4 字节 f32 向量，czp!=0 时）。
- IR 输出：`qa_y`，N 字节 u8（前 n 字节有效，尾部为 0）。
- 依赖的 GC 原语：`dense_u8_f32`、`elem_affine_f32`、`tile_add_f32`、`tile_sub_f32`、
  `tile_mul_f32`、`stock_quant_f32_u8`（均已在 `xmnpu_graph_compiler.py` 的
  ELEM_OPS/TILE_OPS/dense/stock_quant 分支中，含 `interpret`）。
- 限制：csc 必须非零（f32）；公式为 f64 参考四舍五入（RNE）+ clip；不支持 per-channel
  scale/zp、u8 以外的输入输出、广播 shape（QLinearAdd 两输入必须同 shape）。

### 3.2 QConv

```python
from xmnpu_int8_device import build_plan, const_env_from_ir, pack_chunk_b
from xmnpu_int8_ops_proto import build_qconv_ir

ir_qc, plan = build_qconv_ir(model, nd, consts, metas, w_mode="replicated")
```

- `model`：至少含 `{"env": {name: np.ndarray}}`（本原型取 `m["env"][x]` 作为输入激活；
  也可替换为显式传入的 `x` 字节）。`nd`：legacy IR 的 `qconv_i8` 节点；
  `consts`：常量环境；`metas`：`ir["buffers"]`；`w_mode`：`"replicated"`（默认）或
  `"broadcast"`（仅影响 B 打包字节数，节点数相同）。
- `qconv_i8` 节点约定（`xmnpu_onnx_int8._ref_qconv`）：`in=[x, xs, xzp, w, ws, wzp,
  ys, yzp, (b)]`（b 可选），输出 dtype 由 plan 的 `geom.out_dtype` 决定（u8/i8），
  layout 为 NHWC 物理 buffer；`auto_pad`/`pads`/`strides`/`dilations`/`group`/
  `kernel_shape` 在节点 attrs 中，全部由 `D.build_plan` 的几何处理（含 pad、stride>1、
  dilation、depthwise/group、OC 补齐/分块、C 分块）。约束来自 exactconv：
  C≤1024、OC∈{8,16,32,64,128,256,512}、`R*C≤8192`、B row≤8192、partial `|acc|<2^24`、
  `n_pix%R==0`（不足补零）。
- IR 输入（hex/zero 文件，由 `build_qconv_ir` 生成）：
  * `x`：输入激活物理 flat u8 bytes（buffer 名固定为 `x`；要求 A chunk 要么
    `alias_x` 且 `buf=="x"`，要么独立 zero 缓冲 + copy2d 填充）；
  * 若需 pad：`<out>_xpad`（零缓冲）+ `<out>_padbyte`（pad 字节常量）+
    xpad copy2d 节点；
  * 非 alias A 缓冲：`<node>_aN`（零初始化 + copy2d recipes）；
  * B 缓冲：`<node>_ecN_b`（`EO.pack_b` 字节，replicated 或 broadcast）；
  * 共享 `qzero`（max span L×4 零字节 f32）、`qyzp`（max span L×4 f32 yzp 向量；
    yzp==0 时复用 `qzero`）；
  * 每 span：`<node>_sK_r32`、`<node>_sK_bh`、可选 `<node>_sK_bl`（均 `[n_pad, oc]`
    行主序重复的 f32 向量，hex）。
- IR 节点：`copy2d`（A 打包/输出回填）、`exactconv`（spec dict + `n_pix=n_pad`）、
  `tile_{add,sub,mul}_f32` / `elem_affine_f32`（DD 链）、`stock_quant_f32_<out_dtype>`
  （`len=n_pad*oc, W=512, R=L/512, scale=1.0, zp=0`）。
- IR 输出：`nd["out"]`（例如 `v_474_quantized`），`n_pix*OC` 字节 NHWC 物理 u8/i8；
  **输出字节数 = n_pix*OC**（无尾 padding）。
- 限制/风险：int32 wrap 未建模（若某层 `|acc+B|` 溢出 int32，参考 golden 的 int32 语义
  与本 DD 精确和会分叉；两模型所有层实测无溢出）；`n_pix*OC` 需能放入 GC 缓冲；
  原型只对两模型 qconv 形状验证过；`w_mode="broadcast"` 的 GC 常量字节打包已通过
  `interpret`，但设备侧 TMA broadcast 仍未真机验证（沿用 Stage-1 风险）。

### 3.3 聚合验证入口

```python
import xmnpu_int8_ops_proto as P
models = P.S.load_models(["mobile", "shuffle"])
res    = P.run_all_models(write=False)          # 含 shuffle/reduce/maxpool/qadd/qconv
qa     = P.verify_qadd(models)                  # 12 层 + 穷举
qc     = P.verify_qconv(models, w_mode="replicated")   # 108 层
qcb    = P.verify_qconv(models, w_mode="broadcast")    # 108 层
```

`run_all_models(write=True, out_dir=OUT_DIR, qadd=True, qconv=True, qconv_limit=None,
qconv_w_mode="replicated")` 会把每个 case 的 `plan.xkg` 与 `in_*.bin` 写到
`/tmp/kc_conv2_int8/ops_proto/{shuffle_layout,reduce_mean_f32,maxpool_u8,
qlinear_add_u8,qconv_i8}/`（`qconv_i8`/`qlinear_add_u8` 只写最后一层的 plan 样例）。
`verify_*` 返回 dict 含 `mismatch`、`layers`、`elements`、`plan_nodes`、`details` 等。

## 4. 测试证据（全部本地离线）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_int8_ops_proto.py
# PASS: shuffle 3416 nodes/13 blocks, reduce 160 nodes, maxpool 17 nodes,
#       qadd 1788 nodes/12 layers, qconv 257431 nodes/108 layers; all mismatch 0
```

- QLinearAdd：12 层，218,384 元素 0 mismatch；每层 65,536 (a,b) 对穷举 0 mismatch
  （共 786,432 对）；每层 149 节点（2 dense + 38 elem_affine + 61 tile_sub +
  47 tile_add + 1 stock_quant），合计 1,788 节点。
- QConv（replicated）：108 层，8,628,312 元素 0 mismatch；plan 节点 257,431、
  IR 节点 256,834（exact 1,710 = 1,177+533、copy2d 145,834 = 109,645+36,189、
  spans 1,392 = 960+432）；单层最大 16,831 节点；耗时约 11 s。
- QConv（broadcast）：108 层 8,628,312 元素 0 mismatch；节点数与 replicated 相同
  （仅 B 常量字节长度不同）。
- 回归（本次改动只涉及 ops_proto 与其测试，未改 GC/生产文件）：
  在 12:27 并发改动 `tools/xmnpu_onnx_int8.py`（引入 native QDQ lowering：
  `quant_u8`/`dense_u8_f32`/`elem_affine_f32` 替代 legacy `quant_u8_f32` 等）
  之前：`test_xmnpu_int8_survey` 8/8、`test_xmnpu_int8_qadd` 6/6、
  `test_xmnpu_int8_qgap` 5/5、`test_xmnpu_int8_qmm` 5/5、`test_xmnpu_int8_qdq` 6/6、
  `test_xmnpu_int8_device` PASS、`test_xmnpu_int8_quant_dd` PASS、
  `test_xmnpu_int8_slice.py --local-only` LOCAL PASS、
  `test_xmnpu_guard` 184/184 PASS、`test_xmnpu_preflight` 65/65 PASS。
  并发改动之后（12:31 复跑）：`test_xmnpu_onnx_int8` 3/3 PASS、
  `test_xmnpu_int8_qadd/qgap/qmm` 仍 PASS、`test_xmnpu_guard` 184/184、
  `test_xmnpu_preflight` 65/65、本文件测试 PASS；但 **`test_xmnpu_int8_survey`
  3 项失败（qdq_nodes=0、shuffle_blocks=0、workload summary）与
  `test_xmnpu_int8_qdq` setUpClass 报错（legacy quant 节点已不存在）**，均为
  共享语义层改动导致的既有测试失配（不在本任务写范围，已上报 lead/kc-ir）；
  ops_proto 的 shuffle 检测已通过本地 `_find_shuffle_blocks` 自愈为 13 块。

## 5. 限制与遗留风险

1. **int32 wrap 未建模**：QConv 原型用 DD 精确整数和替代 `Int8MergeS32Kernel` 的
   int32 wrap；两模型 108 层实测 `|acc+B|<2^31` 且输出 0 mismatch，但若新模型某层溢出
   int32，需按参考语义补 wrap 或先在分解器保证不溢出。
2. **仅离线**：QAdd/QConv 的 GC.interpret 原型未真机、未进整图 compile；QConv 已有
   v_480 单节点链真机证据，但完整 108 层 GC 计划未上设备。
3. **节点规模**：QConv 全模型 257,431 节点（copy2d 占 145,834，来自 Stage-1 计划未合并
   A 打包），QAdd 1,788；整图 compile 前需按 §4 待办做节点合并/常量预算优化
   （kc-ir 侧负责）。
4. **QMM/QGAP/QDQ 仍缺 GC.interpret 原语 IR 形态**：它们已有切片级离线原型（0 mismatch）
   但未按本次方式产出 GC IR；QGAP 仅当前 mobile 参数组合精确；QDQ quant 生产口径为
   严格 DD 除法（`xmnpu_int8_quant_dd.py`），本次未接入 GC IR。
5. **TMA broadcast 未真机**：`w_mode="broadcast"` 只在 GC.interpret 验证，设备侧
   P1 pitch=0 broadcast 描述符仍待单节点探针。
6. **QAdd 范围**：仅 per-tensor scalar scale/zp、u8 输入输出、同 shape 两输入；
   `czp` 以 f32 向量参与 DD 加（0..255 整数在 f32 精确）；不支持 i8 输入。
7. **布局子图**：shuffle 13 块只覆盖 concat/split/interleave 的 f32 物理缓冲；
   transpose/reshape 在语义层是视图别名，整图 compile 时需由 lowering 处理。
8. **guard/preflight**：本次未改 guard/preflight，相关测试通过；新 GC IR 形态若接入
   生产需 kc-guard2 审核（沿用现有 exactconv/demo/elem/stock_quant ELF provenance）。

## 6. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_int8_ops_proto.py
tools/mlvenv/bin/python tools/xmnpu_int8_ops_proto.py --no-qconv --json   # QAdd 明细
tools/mlvenv/bin/python tools/xmnpu_int8_ops_proto.py --qconv-limit 8 --json
tools/mlvenv/bin/python tools/xmnpu_int8_ops_proto.py --qconv-w-mode broadcast --json
```
