# 玄戒 O3 NPU：stock `gather*TmaSt` raw-node ABI 逆向与真机验证（2026-12-17）

结论：**成功**。通过 LD_PRELOAD shim 抓到 xnnl Gather 的原始内核节点参数，并用自研
`xmnpu_elf_run` 直接调用 stock `gatherInt8TmaSt`（`artifacts/mac-analysis/kernels/elf30_gatherFloat.elf`），
在 2 个配置（axis=0 inner=32 K=5；axis=1 outer=8 inner=1 K=5）上输出与参考逐字节一致：

- case1 `[8,32] axis0 K5` out 160B md5 `e7862b1da5d8833cfbe16a6a60a97b53`（== ref）
- case2 `[8,32] axis1 K5` out 40B md5 `b45cc4925d716c809a5fb93221e7cc36`（== ref）

## 1. 抓取方式

- 在 `tools/npu/src/xnnl_fg_semantics_probe.cpp` 新增子命令 `gatherx`（`gatherx_all`/`gatherx_one`）：
  可配置 rank/dims/axis/K/layout/dt 的 xnnl `xnnlGatherCreateGraph` 小图，自行按坐标映射重排参考并校验。
- 用 `LD_PRELOAD=/data/local/tmp/fsr4_npu/xmnpu/libconvdump.so` 运行 `xnnl_gatherx_probe gatherx`，
  shim 的 `midaGraphAddKernelNode` hook 记录 `gatherInt8TmaSt/gatherHalfTmaSt/gatherUint8TmaSt` 的 11 个参数、
  TMA 描述符字节和节点几何（日志在 `/data/local/tmp/fsr4_npu/gatherx_dump.log`，主机副本 `/tmp/gatherx_dump.log`）。
- 5 个用例 xnnl 输出全部与参考 match（160/160、40/40、320/320、320/320、160/160；`canary_ok=0` 仅说明 xnnl 写到了
  alloc 尾部哨兵之后，不影响内容）。

## 2. 节点几何与 11 个 xparam（`.k_arg` = 3×`0x1300` u64 + 8×`0x1200` u32，nargs=11）

设输入任意 rank 张量，`axis` 为 gather 轴：
- `outer = prod(dims[0:axis])`，`D = dims[axis]`，`inner = prod(dims[axis+1:])`
- 输出 = `[outer, K, inner]`；索引为 rank1 int32 `[K]`

内核节点：
- `dispatchDim = {1,1,outer}`，`gridDim = {1,1,outer}`，`thdblkDim = {32,K,1}`，`sharedMemBytes = 0x20000`
  （xnnl 原始 dump 中 `grid` 与 dispatch 相同；`shared=131072`；`interleave=1 traversal=0`）
- 参数顺序（xparam）：
  0. **64B TMA 描述符(type=1)**：输出缓冲；`p1={inner,K,1}`，`p2={inner,K,outer,1}`，`p3={inner,K,1,1}`，
     fmt：i8/u8=1，f16=2（runner `--arg tma:OUT:FMT:GID:P1:P2:P3` 可直接构造；xnnl dump 里 gid 按 TMA store 序号 0,1,2…，
     word0 无 bit26，而 self runner 的 `build_tma` 带 bit26——实测 self runner 构描述符可用）
  1. data 缓冲 VA（u64 type0）
  2. indices 缓冲 VA（u64 type0）
  3. `outer`  4. `inner`  5. `K`  6. `D`  7. `inner`  8. `K`  9. `1`  10. `1`
     （9/10 在 5 个用例中恒为 1，含义未定，可能为 stride/layout 常量）

## 3. 原始用法（xmnpu_elf_run 真机验证）

```sh
xmnpu_elf_run --elf elf30_gatherFloat.elf --kernel gatherInt8TmaSt \
  --buf DATA:SZ --buf IND:4K --buf OUT:SZ:out \
  --in-file DATA:data.bin --in-file IND:idx.bin \
  --arg tma:OUT:1:0:inner,K,1:inner,K,outer,1:inner,K,1,1 \
  --arg va:DATA --arg va:IND \
  --arg u32:outer --arg u32:inner --arg u32:K --arg u32:D \
  --arg u32:inner --arg u32:K --arg u32:1 --arg u32:1 \
  --dispatch 1,1,outer --block 32,K,1 --grid 1,1,outer --shared 131072 \
  --out-file OUT:out.bin
```

真机脚本：`/data/local/tmp/fsr4_npu/xmnpu/run_gx.sh`、`run_gx2.sh`（经 `.devlock` flock + su 执行）。
其它 dtype：同 ELF 中 `gatherHalfTmaSt`/`gatherUint8TmaSt` 等（kernels 列表 16 个：gatherFloat/Half/Int8/Uint8/
Int16/Uint16/Int32/Uint32 + 同名 TmaSt）。非 TmaSt 版本 nargs=11 但布局可能不同（TMA 描述符->3 指针？未探）。

## 4. 意义与下一步

- 这是**图级数据搬移自由度的关键解锁**：`[outer,D,inner]→按索引 gather→[outer,K,inner]` 可覆盖
  - 通道 Slice（NHWC `[H*W,64]` axis=1 indices 0..15 → `[H*W,16]`）；
  - 通道 Concat（xnnl fg2 同款：A/B 相邻放一个连续缓冲 `[2N,16]`，axis=0 indices `[t,N+t]` 交错 → `[N,32]`）；
  - stride2 子采样（`[H,W,C]` axis=1 取偶列、axis=0 取偶行）；
  - 4 相位 conv / CT2D 的相位抽取；配合 stock `scatternd*`（待抓 ABI）可做输出交错写回。
- 待做：把 `gather` 作为 raw kernel node 接入 `xmnpu_graph_compiler.py`（新增 op 类型：读 data/indices 缓冲、
  生成 TMA 描述符与 8 个标量、按 outer 设 dispatch/grid；多 TMA store 的 gid 分配还需确认上限）、
  接入 ONNX 前端 `Gather/Slice/Concat`、用 shim 抓 `scatternd*` ABI、并扩展到 FSR4 p7/p8 的 C=64 分组拆分与 stride2/CT2D 路径。

## 5. 图编译器接入与真机验证（22:16）

- `tools/xmnpu_graph_compiler.py` 新增 `gather` op：
  IR `{"op":"gather","in":[data],"out":out,"dims":[..]|explicit "outer"/"D"/"inner","axis":a,"K":k,"dtype":"i8|u8|f16","idx_hex":int32 hex}`；
  生成 plan：`tma:OUT:FMT:0:inner,K,1:inner,K,outer,1:inner,K,1,1` + `va:DATA` + `va:IDX` + 8 个 `u32`
  `[outer,inner,K,D,inner,K,1,1]`，`block=32,K,1 dispatch=1,1,outer grid=1,1,outer shared=0x20000 interleave=1 traversal=0`；
  ELF `elf30_gatherFloat.elf`，kernel `gatherInt8TmaSt`/`gatherUint8TmaSt`/`gatherHalfTmaSt`；interpret 同步实现。
- `tools/test_xmnpu_gather_graph.py`：8/8 真机 PASS（i8 axis0/axis1、f16 rank3 axis1、u8 rank3 axis1、i8 通道 Concat 交错、i8 stride2 行抽样、i8 通道 Slice C=16、`tile_add_f16 → gather` 2 节点链 avg 1.03 ms）；host interpret==独立参考。
- 注意 f16 测试数据用有限值（随机位模式含 NaN 时 x86 numpy 与 NPU 的 NaN 规范化可能 9 字节差）。
- 待做：ONNX 前端加 Gather/Slice/Concat、抓 `scatternd*` ABI（输出交错/CT2D）、多 TMA store gid 上限。

## 6. ONNX 前端 `Gather` 接入与真机验证（22:27）

- `tools/xmnpu_onnx_min.py` 新增 `Gather` 节点解析（`axis` 默认 0，支持负轴；data dtype 仅 i8/f16，indices 必须为
  1-D 常量 int32/int64 初始化器，越界/负索引报错）。NHWC 生产者（`Conv`/`QLinearConv`，`meta["nhwc"]=True`）按
  ONNX NCHW 轴 → 物理 NHWC 轴 `{0:0, 1:3, 2:1, 3:2}` 映射；普通 runtime 输入（`nhwc=False`）轴不变。
  `__init__` 对 dtype 6/7 初始值同时保留 `vals`（全部值）与 `val`（首值，兼容 scalar）。
- 输出 `meta = {dt, n, dims: odims(物理顺序), nhwc, buf}`，`odims[phys]=K`。因此 `Conv → Gather(axis=1, K=16)`
  可直接作为下一个 `Conv` 的 NHWC f16 输入（C=16）。
- `tools/test_xmnpu_onnx_gather.py`：本地 host interpret 12/12、真机 12/12 PASS，覆盖 runtime 输入 NCHW
  （f16/i8，axis1/2/3，K=1/16，int32/int64 索引）以及 `Conv(f16 3x3 pad1, 16→16) → Gather`
  （axis1/2/3、全通道 gather），以及 1 例 `Conv(C=32 3x3) → Gather(0..15) → Conv(1x1 C=16)` 链（验证 Gather 输出可直接作为下一 Conv 的 NHWC 输入），同时对照独立 numpy 参考（`Conv` 用 `conv_ref_nchw` + `np.take`）。
- 限制：data 暂不支持 u8（`need_u8` 语义为 1 字节/元素但旧 helper 按 4 字节计数，未接入）；indices 仅常量 1-D；
  尚无 Slice/Concat/Reshape/Transpose 前端 op（可用 `Gather` 覆盖部分通道/空间抽取；输出交错仍需 scatter 类写回）。
