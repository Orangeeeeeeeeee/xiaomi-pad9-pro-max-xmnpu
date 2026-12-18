> **更正（2026-12-17 00:38）：** `NPU_OUT_BASE=16684928` 为错误偏移（K1 读取基址应为 **16687104**，差 2176B=136px）；本文中的旧 golden `e3a34a50…` 与 `1a10067d…` 分别是错位输出，新 golden 为 `ed6a2ac6…` 与 `81cca8ab…`。详见 `notes/o3-npu-k1-offset-fix.md`。

# XNNLFG2：FSR 4.1.2 Lite 全图单子图 NPU 编译（2026-12-16）

> 目标：满足用户要求「编译成在 NPU 跑全图」（m11474），不再由 CPU 胶水拼接 15 个 conv。
> 结果：整网 27 CONV + 12 GATHER + 5 QUANT（Hpad>0）或 25 CONV + 10 GATHER + 3 QUANT（Hpad=0）放进 **一个 xnnl/mida subgraph**，在玄戒 O3 上真机逐位一致（含 540×960、270×480），端到端 frameloop 输出 md5 与旧 golden 完全一致。

## 1. 文件与构建

- 编译器：`tools/npu/xnnlc_fg2.py`（纯 Python 3；用 `tools/mlvenv/bin/python`，仅依赖 numpy 于打包权重/验证路径）
  - 输入 `tools/npu/out/lite_weights.bin`（`tools/npu/export_lite_weights.py` 产出），输出 `.xfg2` 计划与可选 `.json`。
  - 计划格式 magic `XNNLFG2\0`，header `<11IQ>`：ver,H,W,Hp1,Wp1,n_bufs,n_tensors,n_convs,n_ops,input_id,output_id,blob_size，随后 buffer 表（含 id0=const blob）、tensor 表（cls 0=NHWC view / 1=flat / 2=const；含 C,H,W,buf,off,bytes,name）、conv 表（ic,oc,kh,kw,stride,pad,shift,out_dtype,w_off,w_len,b_off,b_len,in_t,out_t,name）、op 表（12×u32：kind,a,b,out,p0..p7）、blob。
- 运行时：`tools/npu/src/xnnl_fg2_rt.cpp`
  - 构建（NDK r27c）：
    ```
    CC=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++
    $CC -std=c++17 -O3 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
      -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 \
      tools/npu/src/xnnl_fg2_rt.cpp -o tools/npu/out/xnnl_fg2_rt
    ```
  - 复用为库：以 `-DXNNLFG2_NO_MAIN` 编译，导出 C API `xfg2_init(plan) / xfg2_run(in,out,&ms) / xfg2_init_ms() / xfg2_total_bytes() / xfg2_shutdown()`；被 `fsr412_lite_frameloop_fg` 以 `--fg-plan <plan>` 集成。
  - CLI：`xnnl_fg2_rt --plan P.xfg2 --input in.bin --output out.bin`，in/out 为 H×W×16 int8 NHWC；主机只做输入零填充/输出裁剪。
- 编译计划示例：
  ```
  tools/mlvenv/bin/python tools/npu/xnnlc_fg2.py compile --weights tools/npu/out/lite_weights.bin \
      --h 540 --w 960 -o tools/npu/out/xfg2/test_540x960.xfg2 --emit-json tools/npu/out/xfg2/test_540x960.json
  ```
  真机目录 `/data/local/tmp/fsr4_npu/xfg2/`（含 5 个形状计划、输入与 golden）。

## 2. 图映射（全 NPU，无 ACT/PAD/ScatterNd/Matmul）

原 Lite 有 15 conv、3 RELU、7 ADD_SHIFT、3 CONCAT、1 D2S_ADD。映射：

| 原语 | 实现 | 说明 |
|---|---|---|
| 15 个卷积 | `CONV`（`xnnlConvCreateGraph`, int8 in/out, shift+bias 走 epilogue） | 原 `lite_ref` conv 语义逐位 |
| 3 个 RELU | 恒等 conv int8→HALF + `QUANT` HALF→UINT8(scale=1,zp=0) + INT8 别名视图 | 整数在 [-128,127] → UINT8 clamp [0,255] 后字节 0..127，bit 等价 `max(x,0)`；**不再用 ACT**（ACT 在 [1,272,480,32] 会 FW hang） |
| 3 个 CONCAT | 连续 pair 视图 `[a|b]` + `GATHER(axis=0)`，索引 `[t, N+t]` 交错 → NHWC `[N,2C]` | 需要 a、b 在同一 buffer 且相邻放置 |
| 7 个 ADD_SHIFT | pair 视图 `[a|b]` → `GATHER` 交错 → 1×1 int8 `CONV`，权重块对角（对 a 通道放 `2^ea`，b 通道放 `2^eb`，shift=eo）| 数学：`RNE((a·2^ea+b·2^eb)/2^eo)`，与 `add_q` 逐位（7 个权重组已验证：add_r[2,1]、add_e0lo[2,1]、add_e0hi[1,2]、add_z3lo[2,2]、add_z3hi[2,1]、add_up[2,2]、add_out[2,2]）|
| D2S_ADD | `GATHER(axis=0)` 行视图 `[4*N1,16]` → `[N0,16]`，按 (dy,dx) 索引 | row = ((h/2)*W1+(w/2))*4+(h%2)*2+(w%2)；pad 像素映射到任意有效行（输出无效区被裁剪）|
| level-1 底部 Hpad 清零（仅 H1%4≠0：270、540）| 恒等 cast conv int8→HALF → `GATHER` 只取有效 H1 行 → `QUANT` 写 `zero_*` 缓冲前 H1 行（分配时已整块清零）→ INT8 视图喂 3×3 conv | `Hpad=ceil4(H/2)-H/2`；`zero_` 缓冲在 runtime `buf_alloc` 后 `cache_start + memset 0 + cache_end` |

- 尺寸统一：Hp1=align4(ceil(H/2))、H1=H/2、Hp0=2·Hp1、W1=W/2、Wp0=2·W1（W 偶数；Lite 输入要求）。**W 无需 4 对齐**（8×12 的 W1=6 逐位通过，只用 H 对齐）。Hpad=Hp1-H1。
- 主机只零填充输入（x0 的 `[Hp0,Wp0,16]`，隐藏行/列 0）与裁剪输出 `[H,W,16]`；全部中间量在 NPU buffer，无 CPU 胶水。

## 3. 真机结果（192.168.233.158:5555，Android 17 / O3）

| 形状 | 计划 | bufs/tensors/convs/ops | 输出 md5 (== lite_ref) | 运行 |
|---|---|---|---|---|
| 8×12 | 70,012 B | 34/57/25/38 | `e81e7c8f6192b756ede2b28e39fb42a4` | ~1 ms |
| 16×16 | 70,652 B | 34/57/25/38 | `a4f89a922ff727571a4e28caec97159e` | ~1 ms |
| 64×40 | 104,444 B | 34/57/25/38 | `32b258bdacd0fffb7066278b47fd3af3` | ~2 ms |
| 270×480 | 2,180,732 B | 41/77/27/44 | `72fa9d99d89115b7e33217e581a83486` | ~23 ms (首次含 init) |
| 540×960 | 8,443,468 B | 41/77/27/44 | `98eb12b1c07c7a5e3be17553a3882127` | 89–90 ms (init ~240 ms) |

- 540×960 连续 5/5 稳定；CU/PERF 矩阵：CU1/P0 213–215 ms，CU1/P2 127–129 ms，CU2/P0 129 ms，**CU2/P2 89–90 ms（默认最优）**。数据 buffer 405.2 MB + blob 8.43 MB（约 414 MB 设备内存）。
- 真机运行命令：
  ```
  adb -s 192.168.233.158:5555 shell 'cd /data/local/tmp/fsr4_npu/xfg2 && \
    LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 \
    /data/local/tmp/fsr4_npu/xnnl_fg2_rt --plan test_540x960.xfg2 \
      --input lite_in_540x960.bin --output /tmp/out_540.bin'
  ```
- 模拟器验收：`tools/npu/fullgraph_model.py` 新增 `--fg2/--fg2-stress/--fg2-table`，对 `lite_ref.run_lite` 全部 `ndiff=0`（5 主形状 + 8×10/14×14/12×10/10×10/6×6/18×12/32×24 + 14 组随机/极端输入；540×960 `max_conv_acc=72700, RNE_ties=6,691,854`）。详见 `notes/xnnl-fg2-plan.md`。
- 端到端 frameloop（GPU pre → 全图 NPU → GPU post）：`fsr412_lite_frameloop_fg --data lite_data --in lite_in_960x540.rgba16f --out fo_fg --frames 10 --fg-plan xfg2/test_540x960.xfg2`
  - 10 帧稳态：total ~87–90 ms（pre 6.0、npu 71–72 [run 66.4]、post 9.5），x0sum=-4448552、outsum=-36855141 恒定；输出 `out.rgba16f` md5 `e3a34a50c141788642d17e05d605811f`（与旧 golden 一致），x0 md5 `be881acc1c39e28916ba52a2f0c49263`，x0_npu md5 `397f512ff054dc2e69820ac9bd39042e`。
  - 60 帧：avg total 92.6 ms（min 84.2, max 144.5；pre 7.6, npu 73.1, post 11.3），输出 md5 不变（≈10.8 fps）。
  - 构建 `fsr412_lite_frameloop_fg`：按 framedloop 原命令加 `-fopenmp -static-openmp`，链接 `xnnl_fg2_rt.o`（`-DXNNLFG2_NO_MAIN`）、`-lvulkan -ldl`。

## 4. 关键坑（已解决，改代码时勿回退）

1. **dmabuf 脏 cache 行**：`midaMemoryAlloc` 后 CPU 缓存可能含全零脏行，NPU 写完 DDR 后 `CacheStart` 会把脏零刷回覆盖输出 → 大输出随机 64B 零块、非确定性。修复：每次 alloc 后立即 `CacheStart+CacheEnd`（`XNNLC_ALLOC_CLEAN`/`O3NPU_ALLOC_CLEAN` 默认开；fg2 另对 `zero_*` 缓冲在 `cache_start` 后 `memset 0` 再 `cache_end`）。
2. **ACT 大形状挂死**：`xnnlActivationCreateGraph` RELU HALF 在 272×480×32 卡死（FW timeout），故全图禁用 ACT。
3. **Pad mode=3 是 WRAP 拷贝输入而非清零**；且 pad int8 不支持 → 改用 `zero_` 预清零 + Quantize 只写有效区。
4. **Gather K>65536 行回绕**：单节点 K>65536 会不写尾部；runtime 自动按 65536 行拆分多节点（idx/out 指针偏移、各自 desc）。
5. **xnnlConvGetDataReorder/conv 形状约束**：H 需满足 `(H+pads-(k-1))%stride==0`，故经 Hp1 对齐处理；W 无对齐要求（仍要 W 偶数给 D2S）。3×3 conv 在 Hp1 不是 4 倍数需要 `Hpad` 处理。
6. **Quantize** sig `(h,sub,axis,group,precision,inDesc,inPtr,scaleDesc,scalePtr,zpDesc,zpPtr,outDesc,outPtr)` 13 参；scale 是除数量 f32；out dtype 取 desc；HALF→UINT8 需 scale HALF、zp UINT8。输入 int8 不支持。
7. **旧 `notes/xnnl-graph-api.md` 的 Activation 参数顺序记反**：设备实测为 in-first `(desc,inPtr,outDesc,outPtr)`，已在该文件标注更正；本方案不依赖 ACT。
8. **后续探针补充**（`notes/xnnl-fg2-probe.md`，ops-graph 2026-12-16 19:08）：Gather 单节点 K>65536 按 65536 行回绕覆盖（分块多节点行偏移 16/32/48/64/128B 可用，本 runtime 已按 65536 行拆分）；Pad WRAP 是循环拷贝；Activation 在同一 exec 仅首次 launch 正确（第 2 次起变 identity），且大形状 4.18M 元素会 FW timeout；Quantize 大尺寸（272×480×32）CU2/P2 仅 2.76 ms 且 100% 正确，验证了用 Quantize+UINT8 clamp 做 RELU 的路线。整图规模实测：level0 concat Gather 1,044,480 行×16B 16 节点 11.3 ms；level1 261,120 行 4 节点 3.48 ms；Gather HALF 129,600 行 2 节点 1.81 ms。

## 5. 现状/后续

- 满足「整网单子图在 NPU 上跑」；代价是每个 glue op 都变成 NPU 节点，540×960 整网 NPU 66–71 ms（旧 15-conv+CPU glue 方案 NPU ~25 ms + CPU glue ~32 ms），端到端 ~87 ms ≈ 11 fps（较旧双路径 ~29 ms 慢，但旧路径依赖 CPU 胶水，违反用户要求）。
- 可继续优化方向：删掉未引用预留 buffer（`m1_r/m2_r/m3_r/p1_hp/p2_hp`，540×960 约 75 MB）；按节点分段并行/多流；去 zero_ 冗余；或与 4.0.2 泛化共用。
- 复现脚本/交付：`tools/npu/xnnlc_fg2.py`、`tools/npu/src/xnnl_fg2_rt.cpp`、`tools/npu/src/fsr412_lite_frameloop.cpp`（增加 `--fg-plan`）、`tools/npu/fullgraph_model.py --fg2*`、计划与 golden 在 `tools/npu/out/xfg2/`、`notes/xnnl-fg2-plan.md`。
