# stock dense quant ABI 破解与真机验证（Quant_*_Gen / elf43）

日期：2026-12-18（task-6, kc-quantraw）
状态：**f16/f32 → i8/u8/i16/u16 全 16 变体真机逐位 PASS（49 用例，0 mismatch）**；i8→f16/f32 无 stock 稠密反量化内核（见 §8）。

交付物：
- `tools/xmnpu_quant_stock_ops.py`：TMA 描述符、9 参节点构造、host 参考 `quant_ref`、adb 设备 runner / CLI。
- `tools/xmnpu_dense_quant_stock.py`：同 API 的入口别名（按任务命名要求；实现仍为 `xmnpu_quant_stock_ops.py`，kc-asm 集成直接 import 后者）。
- `tools/test_xmnpu_quant_stock.py`：49 用例真机自测（shape / tail / 16 dtype 组合 / RNE tie / 饱和）。
- `artifacts/xmnpu/quantraw/quant.elf`（sha256 `7277158824abe5f1d9ebdf4fa25d6402e0fffc54156ef2425edd95c59707f9ac`）、`plan_64x40.xkg`、`out_64x40_i8.bin`、`results.json`。
- 已接入（kc-asm）：`tools/xmnpu_graph_compiler.py` 的 `STOCK_QUANT_OPS`（`stock_quant_{f16,f32}_{i8,u8,i16,u16}`）与 `tools/test_xmnpu_dense_cvt.py` 调用本模块的 `kernel_name / make_scale_zp / geometry / quant_ref`。
- 探针源码（前序 shim/rawq 实验）：`tools/npu/src/xnnl_quant_probe.cpp`、`/data/local/tmp/fsr4_npu/xmnpu/quantraw/q_kn.txt`（xnnlAddQuantKernelNode shim 日志）。

## 1. Kernel 清单与 ELF ABI

源 ELF：`artifacts/mac-analysis/kernels/elf43_Quant_In__half_Scale__half_Outint16_t_Gen.elf`（module `quant_kernel.mida`），复制为 `artifacts/xmnpu/quantraw/quant.elf`。
ELF 内含 **16 个** `Quant_*_Gen` kernel（`artifacts/xnnl/kernel_abi_all.json`）：

| 输入 | scale | 输出 |
|---|---|---|
| float / __half | float / __half | int8_t / uint8_t / int16_t / uint16_t |

命名：`Quant_In{float|__half}_Scale{float|__half}_Out{int8_t|uint8_t|int16_t|uint16_t}_Gen`。

16 个 kernel 的 ELF 元数据相同：
- `k_abi_raw = [0x1000b6c, 0x6640, 0x18]`；`nparams = 9`；`kernel_abi_all.json` 的通用解码 `param_sizes = [8,8,4,4,4,4,4,8,8]`、`param_dtypes = [u64,u64,u32×5,u64,u64]`（把 p0/p1 标为 8B u64；**实际运行时 xparam 表见下，p0/p1 是 64B type=1 struct**，与 shim 证据一致）。
- `resource`: sreg=108, vreg=11, dsmem=128；`stack_size = 32768`；`cache raw = 1031`（`tma_ld_en=1, tma_st_en=1`）；`control raw = 0x6640` → 走 TMA + 可压栈。
- `params` slot：p0 slot0、p1 slot2（u64 ptr64）；p2 slot4、p3 slot5、p4 slot6、p5 slot7、p6 slot8（u32 inline）；p7 slot10、p8 slot12（u64 ptr64）。

## 2. 9 参 ABI（真机反推 + 验证）

节点形状为平坦 `[R, W]`（行主序，输出 `[R, W]`，无 padding/transpose）：

| 参数 | 类型 | 含义 |
|---|---|---|
| p0 | 64B struct (xparam type=1, size=64) | **输出** fp→int 的 TMA 描述符；fmt 1（i8/u8）或 2（i16/u16）；gid=2；`P1={W,R,1}`, `P2={W,R,1,1}`, `P3={W,1,1,1}`；kgraph_run `arg=tma:...` 以 type=1/size=64 内联构造 |
| p1 | 64B struct (xparam type=1, size=64) | **输入** fp 张量的 TMA 描述符；fmt 2（f16）或 3（f32）；gid=1；同 dims |
| p2 | u32 | 0 |
| p3 | u32 | 每个 block 的行数 `rpb`（xnnl 取 `min(R,8)`；1/2/4/8 配对应 dispatch 均 PASS） |
| p4 | u32 | 列数 `W` |
| p5 | u32 | 0 |
| p6 | u32 | 总行数 `R`（必须等于 R，见 §4 证据） |
| p7 | u64 | scale 标量 VA（f16 或 f32，取首元素；per-tensor） |
| p8 | u64 | zero-point 标量 VA（与输出同 dtype，取首元素；per-tensor） |

scale/zp 缓冲：只要首元素可读；本模块分配 256B（`make_scale_zp`），设备只需 4B/1B（f16 2B）。p7/p8 为设备 VA（kgraph_run `arg=va:bufname`）。

### TMA 64B 描述符布局（`tma_struct`）

```
+0x00 u32  word0 = (fmt&7) | (3<<3) | (gid<<5) | (1<<26)      # bit22 必须为 0
+0x08 u16x3  P1 = {W, R, 1}
+0x0e u16x3  P2 = {W, R, 1}; +0x14 u8 = 1
+0x15 5B     VA 低 40 位
+0x1a u16x3  P3 = {W, 1, 1}; +0x20 u8=1, +0x21 u8=1
+0x22 u16x3  {W, 1, 1}
```
- P3 的 [1] 必须为 1（`notes/xmnpu-isa-tile-smem.md`）；kgraph_run 简写 `tma:B:FMT:GID:WxR` 会把 `P3={W,R,1,1}` 写错，故节点必须显式拼 `P1:P2:P3`（`node_line` 已如此）。
- **bit22**：xnnl`AddQuantKernelNode` 的 shim 记录（设备 `quantraw/q_kn.txt`，W=8,R=4）word0=`0x04400059`/`0x0440003a`，即带 `1<<22`（`0x00400000`）；在 O3 上该位使 TMA 不写输出（out buffer 保持 0x55 未变）。raw plan 清除 bit22 后正常。rawq 使用的 word0 为 `0x04000059`（out fmt1 gid2）/`0x0400003a`（in fmt2 gid1）。

## 3. 节点 / launch 几何

- `block=32,1,1`（**硬约束**，见下）；`dispatch = grid = {ceil(R/rpb),1,1}`；`shared=0x20000`（131072）；`interleave=1`；`traversal=2`（0/1 也可用，不改结果）。
- `geometry(W,R)` 默认：`rpb = min(R,8)`，`block=32`，`dispatch = ceil(R/rpb)`。`run_plan(..., block=32)`。
- 真机反证（W=64,R=4 f16→i8，case 常数/随机输入）：
  - `block=32` ndiff=0；`block=64` ndiff=16；`block=128` ndiff=32；`block=256` ndiff=32（W=1024,R=4 block128 ndiff=925；W=128,R=72 block256 ndiff=1606）。
  - 错误模式是宽张量（W>32）cols 32..47 区域输出错误；W≤32 时 block=128 也可能碰巧 PASS（W=8,R=4 最早 PASS），这也是误判来源。
  - `block=16`（TB 非 32 倍数）启动失败 StreamSync=10。
  - 注意 xnnl shim 记录 `xnnlAddQuantKernelNode` 的 `thdblk={32*rpb,1,1}`（128~256）；本 raw 路线的真机结果要求 block=32。原因未深挖（可能线程/block 语义与 xnnl 其它配置差异）。
- `p3/p6` 语义反证（W=64,R=40 随机）：
  - p3=1/2/4/8 配 dispatch=ceil(R/p3) 均 ndiff=0；p3=8 dispatch=1 只算前 8 行（ndiff=2048=32×64）；p3=16 dispatch=1 只算前 16 行（ndiff=1536）；p3=4 dispatch=1 → ndiff=2304（36×64 行未写）。
  - p6=1/8 时 ndiff=2496/2048；p6=R=40 才 ndiff=0 → p6 = 总行数 R。
  - p3=240 block=32 dispatch=1 在 R=240 失败（ndiff=10359），故不要用大 p3；rpb ≤8、rpb=8/dispatch=30 在 320×240 正确。
- `run_plan` 输出比对前把 `quant_ref` 展平（`reshape(-1)`）；否则 2D/1D broadcasting 会误报。

## 4. 数值语义（真机逐位验证）

```
scale_val = (scale_dtype=='f16') ? float(float16(scale)) : float(float32(scale))
inv       = float32(1.0) / float32(scale_val)
v         = float32(x) * inv
q         = rint_rne_to_int(v) + int(zp)     # ties-to-even
y         = clamp(q, out_min, out_max)       # 饱和到输出 dtype
```
- 是 **f32 倒数乘法**，不是除法：f16 输入 + f32 scale=0.3 时，`x/scale` 有 8/4096 个不匹配；`x*(1/scale)` 0 个。
- f16 scale 先按 f16 取值再转 f32 取倒数：f16 scale=0.3 用 f16 值（0.300048828125）才 0 不匹配，用原始 0.3 有 2/3 不匹配；在 f16 域用 `half(x)*half(1/half(scale))` 有 46/4096 不匹配 → 说明计算在 f32 域。
- RNE ties-to-even（不是远离零半舍入）：`x=k*0.25, scale=0.5` 产生正负 .5 tie，f16/f32→i8/u8(zp=128) 4 组全 ndiff=0。
- zero-point 为整数相加后饱和：`-5/0/128/-300/0/32768/0/40000` 等全 PASS。
- 与 `xnnlQuantizeCreateGraph`（notes/o3-npu-epilogue-relu.md 的真机语义 `clamp_outdtype(RHA(x/scale)+zp)`，RHA=远离零）**不同**。需要 RNE 时用 elf43 `Quant_*_Gen`；需要 RHA/除法时用 xnnl 图 Quantize。

## 5. 16 dtype 组合与饱和验证

`tools/test_xmnpu_quant_stock.py` 49 用例全 PASS（`artifacts/xmnpu/quantraw/results.json`：`all_pass=true, cases=49`）：
- `in_dtype ∈ {f16,f32}` × `scale_dtype ∈ {f16,f32}` × `out_dtype ∈ {i8,u8,i16,u16}`，每种 2 组 `scale/zp`：共 32 例（W=37,R=11，scale 0.3/0.7，zp ∈ {0,-5} / {128,0} / {0,-300} / {32768,0}）。
- tie 4 例、饱和边界 4 例（±1e4、±300、±128、127.5/128 等）全 ndiff=0 maxerr=0。
- 饱和/舍入/反推公式均与 `quant_ref` 逐位一致。

## 6. 多 shape 真机结果（f16→i8，scale=0.0124752065, zp=0）

| 用例 | W×R | 元素数 | 输出字节 | rpb/block/dispatch | ndiff | 设备 launch 行 |
|---|---|---|---|---|---|---|
| req 64x40 | 64×40 | 2560 | 2560 | 8/32/5 | **0** | LaunchGraphAsync=0 Sync=0 (1.003 ms) |
| req 128x72 | 128×72 | 9216 | 9216 | 8/32/9 | **0** | — |
| req 320x240 | 320×240 | 76800 | 76800 | 8/32/30 | **0** | (1.639 ms) |
| tail 63x41 | 63×41 | 2583 | 2583 | 8/32/6 | **0** | (1.537 ms) |
| tail 127x73 | 127×73 | 9271 | 9271 | 8/32/10 | **0** | — |
| tail 321x241 | 321×241 | 77361 | 77361 | 8/32/31 | **0** | — |
| FSR4 大小 | 960×540 | 518400 | 518400 | 8/32/68 | **0** | (1.573 ms) |
| 单行 | 8192×1 | 8192 | 8192 | 1/32/1 | **0** | — |
| 单列 | 1×8192 | 8192 | 8192 | 8/32/1024 | **0** | — |

- `results.json` 记录每例 kernel 名、plan 参数、`rc/ndiff/maxerr`、device 日志摘录。`plan_64x40.xkg`/`out_64x40_i8.bin` 为样例产物。
- 说明：64×40/128×72/320×240 元素数分别是 512×5/512×18/512×150（字节亦为 512 倍数）；另加了非 512 尾块形状。
- 输入 320×240 的 f16 输入 153.6KB > shared 128KB 仍正确（TMA 流式处理，不要求整张塞 shared）。
- 计时是 `xmnpu_kgraph_run` 的 graph launch+sync（约 1.0–1.6ms，含 launch 固定开销）；不是裸内核周期数。

## 7. xnnl / shim 观察（为何走 raw）

- 设备 `quantraw/q_kn.txt`（`xnnlAddQuantKernelNode` 的 LD_PRELOAD shim，W=8,R=4）：kernel `Quant_In__half_Scale__half_Outint8_t_Gen`；`dispatch={1,1,1}, thdblk={128,1,1}, shared=131072, interleave=1, traversal=2`；p2=0,p3=4,p4=8,p5=0,p6=4；p7/p8 为 scale/zp VA（和 cmd 顺序一致）。
- xnnl 侧该节点写出的 TMA word0 带 bit22（0x04400059/0x0440003a）；raw 清 bit22 并用 block=32 才逐位正确。
- xnnl 图的 `quant.mida`/`quantPerLayer`（elf04）是 SIMT 另一族实现（语义 RHA+除法，见 notes/o3-npu-epilogue-relu.md），不是 elf43 的 TMA `Quant_*_Gen`；两条路不要混。
- shim 的 xparam 表：`p[00] size=64 type=1`（out TMA，`struct0` 前 8B `59 00 40 04`=0x04400059），`p[01] size=64 type=1`（in TMA `3a 00 40 04`=0x0440003a），`p[02..06]` u32(0,4,8,0,4)，`p[07]/p[08]` u64 VA（scale/zp）。即参数顺序 = TMA out / TMA in / u32×5 / u64 scale VA / u64 zp VA；`kernel_abi_all.json` 把 p0/p1 标成 8B u64 是 `.k_arg` 解码差异，实际调用必须传 64B TMA struct（kgraph_run `arg=tma:...` 已如此）。

## 8. i8→f16/f32 反量化结论（无 stock 稠密内核）

`artifacts/xnnl/kernel_abi_all.json` 全 65 ELF 核对：
- elf43 `quant_kernel.mida` 16 个 `Quant_*_Gen`：输入只接受 float/__half；**没有 INT8/UINT8 输入**。输出只有 int8/uint8/int16/uint16，无 f16/f32 输出。
- elf04 `quant.mida`（quantPerLayer / quantPerChannel / quantPerGroup，36 个）：同样是 fp 输入 → int8/uint8/int16/uint16 输出；per-channel 核（`quantPerChannel__half__halfint8_t` 等）可作 per-channel 量化后续（本次只破 per-tensor Quant_*_Gen）。
- elf23 `dequant_add.mida`：`DequantAdd`（fp→f16/fp+残差）与 `DequantQuant_{f16,f32}_{s8,s16}`（fp 输入→int16 输出，8 参：4 TMA + 2 u32 + 2 u64 outq/outzp），**不是 i8/u8 → f16/f32**。
- 其余 ELF 中无独立 dense dequantize/cast int8→f16 内核（TransposeQuantAdd 只是带转置/相加，输出仍量化类型）。
- 因此若 p0 e2e 需要 i8→f16：stock 路线只能用 identity `convSplitHW`（i8 输入/权重 + f16 输出，前序 notes 已验证）绕行，或走自研 tile / kc-asm dense cvt；**不能**用 elf43/elf23 的 stock 稠密核完成。

## 9. 限制与后续

1. 本内核 **per-tensor**（scale/zp 各取标量首元素）；per-channel 量化（如 FSR4 p0/p3/p6 多 scale）当前需 channel-split 多次调用或等 kc-asm 稠密 cvt 接入；elf04 quantPerChannel 尚未做 raw ABI。
2. `block=32` 与 p3/p6 约束的底层原因未继续深挖；目前按 `rpb=min(R,8), block=32, dispatch=ceil(R/rpb)` 生产使用即可。
3. `shared=0x20000` 的硬需求、scale/zp 对齐/最小缓冲大小未测（256B 缓冲已够）。
4. RNE 语义与 xnnl 图 Quantize 的 RHA 语义不同；下游若需与 xnnl 一致请显式选路。
5. `xnnlAddQuantKernelNode` TMA bit22 的非零导致无输出；若坚持走 xnnl 节点 API 需绕过其描述符构造。
   非有限输入（±inf/NaN）未纳入 49 用例：`quant_ref` 对 `+inf` 的 numpy int64 cast 与设备饱和行为不同（kc-asm 已在 `notes/xmnpu-dense-cvt.md` 记录并要求测试用有限输入）；当前参考只保证有限值。
6. 复用命令：
   - 设备自测：`tools/mlvenv/bin/python tools/test_xmnpu_quant_stock.py`
   - 单次：`tools/mlvenv/bin/python tools/xmnpu_quant_stock_ops.py --W 64 --R 40 --in-dtype f16 --out-dtype i8 --scale 0.0124752065 --zp 0`
   - 设备：`192.168.233.158:5555`；设备目录 `/data/local/tmp/fsr4_npu/xmnpu/quantraw`；须 `su -c "{ flock -x 0; ... } 0< /data/local/tmp/fsr4_npu/.devlock"` + `LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64`。

样例 plan（`artifacts/xmnpu/quantraw/plan_64x40.xkg`）：
```
buf in 5120 in
buf out 2560 out
buf scale 256 in
buf zp 256 in
node q1 quant.elf Quant_In__half_Scale__half_Outint8_t_Gen arg=tma:out:1:2:64,40,1:64,40,1,1:64,1,1,1 arg=tma:in:2:1:64,40,1:64,40,1,1:64,1,1,1 arg=u32:0 arg=u32:8 arg=u32:64 arg=u32:0 arg=u32:40 arg=va:scale arg=va:zp block=32,1,1 dispatch=5,1,1 grid=5,1,1 shared=0x20000 interleave=1 traversal=2 subgrid=0 gridid=0
```
