# O3 NPU 内核级优化：CONCAT / QUANT（V4 540x960）

日期：2026-12-16 23:45。设备：`adb -s 192.168.233.158:5555`，锁 `( { flock -x 0; <cmd>; } < /data/local/tmp/fsr4_npu/.devlock )`。
运行环境：`/data/local/tmp/fsr4_npu`；`xnnl_fg4_rt` 已默认 CU4/P5 + `midaDeviceSetDefaultPerformance(5)`（freq 显示 440MHz 但性能等效 1530 档）；
计划 `xfg4/fg4_540x960.xfg4`，golden md5=98eb12b1c07c7a5e3be17553a3882127；探针 `perf/perf_fg4_probe`（源码 `tools/npu/src/perf_fg4_probe.cpp`，`#include xnnl_fg4_rt.cpp`）。

## 0. 结论 TL;DR

1. **CU4P5 复核**：V4 全图 21.642–23.180ms（5 次，min/med），逐位 golden 通过。solo 总 min 35.4ms（in-graph 有流水重叠）；净耗时（扣除 ~0.7ms 单节点 launch+sync 基线）分布：
   - 20 CONV（含 3 个 cast conv）净约 13–15ms；3 QUANT 净约 7–8ms；7 CONCAT 净约 5.5–7ms；GATHER 净约 0.7–1ms。CONCAT/QUANT 合计约占全图 55%+（与 §2 一致）。
2. **CONCAT**：所有大张量通道拼接走 rank2 FLOAT raw-byte 视图 + `concatFloat_normal`（8 参标量核，无 TMA），净带宽约 12–20GB/s，明显低于 cast/conv（33–44GB/s）。`concatFloat_TMA_*`（5 个变体）在 API 层只对 rank≥3 生效，且实测：大 shape `create rc=2` 或 `sync timeout`，中 shape 输出错误（>1MB 级），可用 shape 也比 normal 慢 2–10×。**结论：公开 API 无更快的逐位替代**；TMA 路线只有 raw kernel-node 才可能绕开 API 限制，但参数语义未解，未验证（见 §3 TODO）。
3. **QUANT**：`quant.mida`（elf04）只有 3 类 36 个 SIMT 核（PerLayer/PerChannel/PerGroup × dtype），**无 TMA 核**；TMA 版在 `quant_kernel.mida`（elf43，16 个 `Quant_In*_Scale*_Out*_Gen` 9 参核），只能通过 raw kernel-node 调；`xnnlAddQuantKernelNode` 已被其他同学实测不可用（notes/o3-npu-graph-minimization.md:524）。当前 HALF→UINT8 per-layer 净带宽 ~18–22GB/s，已是公开 API 最快路径。**float/half swap 或改名调其他内核**：受 dtype 绑定限制（FLOAT 输入+HALF scale create=3），且语义不等价；不可行。
4. **可落地的提速不在核内**：CONCAT 是纯 byte shuffle（无算术），QUANT 是 RHA+clamp；要消除这两类节点需改图（V6 的 UINT8 producer / 融合），但 conv epilogue 的 RNE 与 Quantize 的 RHA 叠加会产生非逐位误差（见 notes/o3-npu-epilogue-relu.md），**逐位精确前提下无收益**。若接受误差，ReluA 省 3 QUANT 节点，收益约 2–3ms/帧（需 lead 决策）。

## 1. CU4P5 实测（`--cu 4 --perf 5`，freq 440MHz，reps 7/21，warm 1/2）

### 1.1 full
`full --plan xfg4/fg4_540x960.xfg4 --input xfg4/lite_in_540x960.bin --golden xfg4/lite_out_540x960.bin --cu 4 --perf 5 --reps 5 --warm 1`
`lr=0 min=21.642 med=23.180 avg=23.060 reps=5 md5=98eb12b1c07c7a5e3be17553a3882127 verify=0 mism=0 f0=440000000 f1=440000000 init=61.7`

### 1.2 kinds（同类节点累计，含重复 launch 基线）
| kind | xnnl nodes | min ms | med ms |
|---|---|---|---|
| conv1x | 20 | 7.390 | 8.858 |
| conv2x | 40 | 13.166 | 14.331 |
| conv3x | 60 | 20.661 | 22.402 |
| quant1x | 3 | 6.394 | 7.117 |
| quant2x | 6 | 10.265 | 11.206 |
| quant4x | 12 | 19.028 | 20.389 |
| concat1x | 7 | 8.709 | 9.159 |
| concat2x | 14 | 14.663 | 14.955 |
| concat4x | 28 | 28.047 | 28.621 |
| gather1x | 1 | 2.317 | 3.003 |
| gather8x | 8 | 7.121 | 7.981 |
| gather32x | 32 | 15.807 | 17.708 |
| conv+quant | 23 | 11.751 | 13.392 |
| conv+concat | 27 | 15.573 | 17.865 |
| conv+gather | 21 | 8.685 | 10.643 |
| concat+quant | 10 | 14.120 | 14.649 |
| all1x | 31 | 19.362 | 20.779 |
| all2x | 62 | 38.691 | 41.567 |
| all3x | 93 | 55.607 | 59.326 |

### 1.3 solo 单节点（每 op 独立 subgraph + 同计划输入，21 reps；min/med）
op0 CONV 0.942/1.004; op1 CONV 0.894/0.944; op2 CONV(cast) 1.207/1.280; op3 QUANT 3.096/3.456; op4 CONV 0.946/1.027; op5 CONCAT 2.498/2.723; op6 CONV 0.944/1.158; op7 CONV 0.863/0.930; op8 CONV 0.728/1.015; op9 CONCAT 1.443/1.628; op10 CONV 0.657/0.896; op11 CONV(cast) 0.667/0.987; op12 QUANT 1.865/2.146; op13 CONV 0.833/0.926; op14 CONCAT 1.136/1.687; op15 CONV 0.900/0.946; op16 CONCAT 1.212/1.317; op17 CONV 0.439/0.854; op18 CONCAT 1.431/1.619; op19 CONV 0.878/1.000; op20 CONV(cast) 0.640/0.825; op21 QUANT 1.866/2.087; op22 CONV 0.951/1.027; op23 CONCAT 1.712/1.823; op24 CONV 0.982/1.097; op25 CONV 1.068/1.323; op26 CONV 1.121/1.167; op27 CONV 1.012/1.155; op28 GATHER 1.439/1.683; op29 CONCAT 2.586/3.273; op30 CONV 1.017/1.457.

### 1.4 分类净耗时/带宽估算（solo min 减 0.7ms 基线）
- CONCAT（rank2 FLOAT normal）：op5 33.18MB/2.498ms（净 ~1.8ms ≈18GB/s）；op9 10.45MB/1.443（净~0.7ms≈15）；op14 16.71MB/1.136（净~0.44≈38，噪声大）；op16 8.36MB/1.212（净~0.5≈16）；op18 12.54MB/1.431（净~0.7≈18）；op23 16.71MB/1.712（净~1.0≈17）；op29 33.18MB/2.586（净~1.9≈17）。**净带宽 12–20GB/s**。
- QUANT：op3 49.77MB/3.096ms（净~2.4ms≈21GB/s）；op12/op21 25.07MB/1.866ms（净~1.15ms≈22GB/s）。**净 ~18–22GB/s**。
- 对照：CONV 净带宽约 30–44GB/s（ops1/7/10/17/20 等小 conv 基线占主导；3x3 conv 计算为主）。
- 一致性：solos 全 op min 合计 35.4ms >> full 21.6ms，节点间流水重叠约 40%。

## 2. CONCAT 内核路径与 ABI

### 2.1 API 行为（tools/npu/src/xnnl_concat_bytes_probe.cpp 实测，golden 对照）
- 签名：`xnnlConcatCreateGraph(h, sub, int axis, outDesc, outPtr, inDescs[], inPtrs[], int n, int arg8)`；只接受 FLOAT（half/int8 create rc=1）；rank4 NHWC：axis 0/1/3/-1 可，axis=2 rc=2；n=1 SIGSEGV；n=3 在后续还有节点时输出损坏（runtime 用两次 n=2 拼接绕开）。
- rank2 视图（runtime 实际路径）：任意大尺寸都选中 `concatFloat_normal`（8 参），axis=1 做通道 C/4 交错（out dims {H*W, C/4}），axis=0 做行拼接。arg8=0 与 0x800000 均 rc=0 输出一致（normal 路径 arg8 无效）。
- rank4 大尺寸走 TMA 分支：`136x240x4→8` 正确但 1.5–1.7ms/1MB（比 normal 慢 ~10×）；`136x480` 输出错误；`272x480`/`544x960` 等 sync timeout 或 create rc=2；`arg8` 影响 TMA 策略选择（0x800000 与 0 不同）但仍不可用。
- 分派证据：wrapper `xnnlConcatCreateGraph` planner `sub_584b94` 读 ctx+0x9c 策略 ID，表 CSV `0,32,9,26,3,49,66,29,141,6,69`（[vaddr 0x45e16 附近]）→ ID0-9 = TMA_{thread,warp,block_0/1/2} 各两套；ID>10 → rc=2；rank2 走 ID10 normal。rank≥3 中 outBytes 比较 arg8>>1 决定具体 TMA 变体。

### 2.2 concat.mida（elf17，bss 655360）内核 ABI（artifacts/xnnl/kernel_abi_all.json）
| kernel | n | arg sizes | dtypes | cache/grid | sreg/vreg/dsmem |
|---|---|---|---|---|---|
| concatFloat_normal | 8 | 8,4,8,8,4,8,4,4 | u64,u32,u64,u64,u32,u64,u32,u32 | raw1028 / grid0 | 28/21/0 |
| concatFloat_TMA_thread | 9 | 8,8,4,4,4,4,4,8,8 | u64,u64,u32×5,u64,u64 | raw7 (tma ld/st) / grid raw7 en[1,1,1] | 56/8/128 |
| concatFloat_TMA_warp | 9 | 同上 | 同上 | 同上 | 56/5/128 |
| concatFloat_TMA_block_0 | 9 | 8,8,4,4,4,4,8,8,8 | u64,u64,u32×4,u64×3 | raw7 / grid raw3 en[1,1,0] | 76/5/128 |
| concatFloat_TMA_block_1 | 9 | 同上 | 同上 | raw7 / grid raw1 en[1,0,0] | 76/4/128 |
| concatFloat_TMA_block_2 | 9 | 同上 | 同上 | raw7 / grid0 | 48/4/128 |
- TMA 核使用 tensor-map（cache/tma_ld/tma_st=1），参数含 8 字节指针/描述符字段；具体 9 参语义未完全解包（TODO）。

## 3. QUANT 内核路径与 ABI

- `xnnlQuantizeCreateGraph(h, sub, int axis, int group_size, int precision, inDesc, inPtr, scaleDesc, scalePtr, zpDesc, zpPtr, outDesc, outPtr)`；语义 `clamp_outdtype(RHA(x / scale) + zp)`（RHA=半值远离零；RNE 是 conv 用的）；mode 由 scale 元素数决定：1 → PerLayer，== in.dim[axis] → PerChannel，否则 PerGroup。
- `quant.mida`（elf04）36 核：`quantPer{Layer,Channel,Group}{InDtype}{ScaleDtype}{OutDtype}`：PerLayer n=6 args[8,8,8,8,4,4]；PerChannel/PerGroup n=10 args[8,8,8,8,4×6]；全部 cache raw1028（**无 TMA**）、grid0、stack32768。
- `quant_kernel.mida`（elf43，bss 2097152）16 核 `Quant_In{float,__half}_Scale{float,__half}_Out{int8_t,uint8_t,int16_t,uint16_t}_Gen`：n=9 args[8,8,4,4,4,4,4,8,8] (u64,u64,u32×5,u64,u64)，cache raw1031（tma_ld/st=1），resource raw16780140，sreg108/vreg11/dsmem128。**公开 API 不可达**；`xnnlAddQuantKernelNode` 现存但不可用（notes/o3-npu-graph-minimization.md:524；参数语义未解）。
- V4 使用 HALF→UINT8 per-layer（scale=HALF 1.0, zp=INT8 0, axis=3, group=1, precision=0）→ `quantPerLayer__half__halfuint8_t`。
- dtype 支持：in HALF/FLOAT；scale 与 in 匹配（FLOAT in+HALF scale → create rc=3；HALF in+FLOAT scale 有对应核未单测）；out INT8/UINT8/INT16/UINT16；FLOAT 输入→INT8 等亦可。
- 无更快公开变体；`precision`/`group_size` 不影响 HALF→UINT8 per-layer 耗时（w4 被忽略，早前已验证）。

## 4. 更快的逐位实现评估

1. **CONCAT**：纯 byte shuffle，无算术。公开 API 唯一快路径是 rank2 `concatFloat_normal`（8 参标量 SIMT），净带宽 12–20GB/s。TMA 版被 planner 在 API 层限制/错误，且实测更慢。raw kernel-node 调 `concatFloat_TMA_block_0` 需解包 9 参 + tensor-map 描述符（cache/tma_ld/tma_st），本轮未完成；从 TMA 在可工作 shape 的吞吐(~1GB/s 级)看，**即使打通也不太可能超过 normal 核**。
2. **QUANT**：公开 API 只有 SIMT `quantPerLayer` 类核，无 TMA 变体。`quant_kernel.mida` 的 `Quant_*_Gen` 16 核带 TMA ld/st，可能更快，但只能 raw kernel-node + 未解包参数（blocker）。按当前 18–22GB/s，若 TMA 可达上限 30–40GB/s，3 个 QUANT 净 ~7ms 可省 ~2–3ms；**待解包后可试**。
3. **图级融合**：`quant_m*` 是 ReLU（HALF→UINT8, scale=1, zp=0 = clamp[0,255]）。conv epilogue 只能做 RNE+clamp（`UINT8` out 直接 clamp[0,255] 但舍入 RNE）与 Quantize 的 RHA 不同，且 >127 行为不同（ReluA 保留 128..255）；notes/o3-npu-epilogue-relu.md §5 实测非逐位。**逐位精确前提下不可融合**；若可容忍 ~10⁻³ 级失配，ReluA（producer conv 直接 out UINT8）可每点省 1 节点（3× Quantize 消除，约 2–3ms/帧）。
4. **异步/并行**：`async`、AddBarrier/Nop、CU/PERF/L2B/VA/FENCE/DMASplit 等旋钮均已扫（notes/o3-npu-perf-v4.md §3），CU4P5 为当前最优；CONCAT/QUANT 在单 subgraph 内已流水重叠（in-graph 比 solo 和少 40%），无独立可并行空档。

## 5. 复现命令

```bash
# 设备（锁内）
( { flock -x 0; export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; cd /data/local/tmp/fsr4_npu; \
  ./perf/perf_fg4_probe full  --plan xfg4/fg4_540x960.xfg4 --input xfg4/lite_in_540x960.bin --golden xfg4/lite_out_540x960.bin --cu 4 --perf 5 --reps 5 --warm 1; \
  ./perf/perf_fg4_probe kinds --plan xfg4/fg4_540x960.xfg4 --input xfg4/lite_in_540x960.bin --cu 4 --perf 5 --reps 7 --warm 1; \
  ./perf/perf_fg4_probe solo  --plan xfg4/fg4_540x960.xfg4 --input xfg4/lite_in_540x960.bin --cu 4 --perf 5 --reps 21 --warm 2; } < /data/local/tmp/fsr4_npu/.devlock )
```

## 6. 文件/证据
- 探针源码：`tools/npu/src/perf_fg4_probe.cpp`（含 `xnnl_fg4_rt.cpp`，含 full/solo/kinds/setperf/sweep... modes）。
- 编译产物：`tools/npu/out/perf/perf_fg4_probe`；设备：`/data/local/tmp/fsr4_npu/perf/perf_fg4_probe`。
- 内核 ABI：`artifacts/xnnl/kernel_abi_all.json`；concat 探针：`tools/npu/src/xnnl_concat_bytes_probe.cpp`。
- 历史数据：`notes/o3-npu-perf-v4.md`（§1–§5）、`tools/npu/out/perf/v4_*.txt`。

## 7. V6 收尾说明（2026-12-17 00:08）

- `notes/o3-npu-perf-v4.md` 的 per-op/kinds/solo 结论与本次 CU4P5 复核一致（同套 solo/kinds 数据与节点归类），可直接用于 540x960 V4 性能预算。
- **V6 fast slim（24 ops/18 conv，540 run 15.0–15.5ms）针对性一句话**：V6 已用 UINT8 producer 消掉 3 个 Quantize（QUANT 无公开 TMA/更快核，已无核内收益）；若 V6 仍保留 CONCAT 节点（5–7 个），公开 API 下仍只能走 rank2 FLOAT `concatFloat_normal`（净 12–20GB/s，TMA 路线实测更慢/不可用），唯一可再挖的是 raw kernel-node 调 TMA（参数未解，先不动）；除此之外 CONCAT 字节搬移无可避免，建议 V6 预算直接按每 concat ≈ max(0.7ms 基线, in+out bytes / 15GB/s) 计。
Open objectives: raw concat TMA / quant_kernel Gen 参数解包（低优先级，阻塞）；V6 CONCAT 预算按上述经验式计入（done in note）。
