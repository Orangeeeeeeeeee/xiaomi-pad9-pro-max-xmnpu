# xmnpu 图编译器（ONNX 子集 JSON IR → xmnpu_kgraph_run 计划）笔记

更新时间：2026-12-17 15:10

## 交付
- `tools/xmnpu_graph_compiler.py`：把类 ONNX 的 JSON IR（inputs/nodes/outputs）编译成
  `xmnpu_kgraph_run --plan` 文本（`buf ...`、`node ...`、`edge ...`），同时内置 numpy
  参考解释器，输出各输出张量 fnv64（与 C runner 的 FNV 实现一致：offset basis 为
  `1469598103934665603`，即标准 64 位 FNV-1a 常量少一位十进制的版本）与 hex64。
- IR 中每个节点是 SSA 输出；编译器自动根据“哪个节点产生了我节点的输入”生成 `edge`
  数据依赖（`midaGraphAddDependencies`）。

## 当前支持的原语（= 已完成真机验证的自研内核）
| op | kernel | 语义 |
|---|---|---|
| copy | copyKernel (asm_copyKernel.elf) | out[i]=in[i], i<len (u8) |
| zero | zeroKernel (asm_kernels.elf) | out[i]=0 |
| fill (0xAB/0xA5) | fillKernelAB / fillKernelA5 | out[i]=const |
| not_u8 | notU8Kernel | out[i]=~in[i] (0x702 b4=0x05) |
| abs_f32 | absF32Kernel | out[i]=fabsf(in[i]) (0x702 b4=0x0a) |

二进制/ALU 核心指令（0x602 家族等）仍在解析（kc-isa2/kc-tiler），一旦内核生成器
（tools/xmnpu_kernels.py）新增 add_u8/add_shift/relu_u8/quant 等内核，把其 ELF/kernel
和参数约定加入 `OPS` 表与解释器即可。

## 真机验证（2026-12-17 15:05，tree-ac58dd6671a9e29b）
测试 IR：输入 x（300B，init=in，模式 byte i=(i*37+11)&0xff）；
node0 copy x→y、node1 fillAB x→f、node2 not_u8 y→n（自动 edge n0→n2）、node3 zero x→z；
输出 y/f/n/z 的 device fnv64：
- y `29415a311410046f`、f `4ef27e096de400af`、n `d953593a07f9d823`、z `41f0541e324cbb13`
全部与本地 numpy 参考逐字节一致（注：runner 的 "out" 初始化=0x55 哨兵，size 含 4096
对齐余量，解释器已按 0x55 填充尾部；`hex:` 输入仅用于本地参考，plan 文本中 kgraph_run
只接受 zero/in/out 三种 init）。

复现：
```
tools/mlvenv/bin/python tools/xmnpu_graph_compiler.py ir.json --plan p.plan --expected e.json --print-plan
adb -s 192.168.233.158:5555 push p.plan /data/local/tmp/fsr4_npu/xmnpu/
adb ... shell 'su -c "{ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu; LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 timeout 15 ./xmnpu_kgraph_run --plan p.plan --elf-dir .; } 0< /data/local/tmp/fsr4_npu/.devlock"'
```

## 扩展：tile 向量内核 + TMA 参数（2026-12-17 15:26 真机验证）

- `xmnpu_kgraph_run.cpp` 新增参数（编译产物 `tools/npu/out/xmnpu_kgraph_run_tma`，165592 B，
  md5 `08178311ea584a217ecaf6321c048b0c`）：
  - `arg=tma:NAME:FMT:GID[:WxR|P1:P2:P3]`：运行期按缓冲 VA 构造 64 B TMA 描述符
    （xparam type=1；`fmt` 3=f32 4B、2=f16 2B、1=u8 1B；word0=`fmt|3<<3|gid<<5|1<<26`，bit22=0）。
  - `--in-file NAME:PATH`：运行前把文件字节写入缓冲（自动 cache 同步）。
- `tools/xmnpu_graph_compiler.py` 增加 `TILE_OPS`（`tile_{add,mul,min,max,copy}_{f32,f16,u8}`；
  u8 mul 因 stock 模板异常被排除）：每个节点 = `block=512 traversal=0 shared=0x20000`
  + 3×`tma:<A|B|C>:<fmt>:0|1|2:512x1` + 3×`u32:0`，ELF 取 `artifacts/xmnpu/tile/elfs/demo_add_*.elf`
  （需复制到设备 `--elf-dir` 目录），单 tile 512 lanes（f32 2KB、f16 1KB、u8 512B）。
  numpy 解释器按 dtype/alu 精确模拟；u8 add 为 mod-256 回绕。
- 真机验证（5 节点混合 dtype 图，`/tmp/lead_tile_test/tile_ir.xkg`）：`tile_add_f32`→`tile_mul_f32`→
  `tile_max_f32`，`tile_add_u8`，`tile_copy_f16`；graph-launch 1.406 ms；输出 fnv64 与解释器全 MATCH：
  y `2388f22cae212b83`、z `bd875969dcab2a43`、u `af5fa6c571f91d83`、v `41bb129b13ad5f83`。
- 限制：仍受 kc-multiblock（多 block/大缓冲）与缺减/乘加/量化/卷积内核约束，单 tile 需
  多节点分块；下一步接入 `kc-multiblock` 结果与 kc-isa2/kc-asm 新内核。

## 多 block 大缓冲（kc-tiler 突破，2026-12-17 15:40 验证）

- TMA 64B 描述符配方（stock DemoAddKernel/自建 demo_add_* 模板，每 block 512 线程 = 1 行 512 lanes）：
  - `p1`/`p2` 张量形状 = `{W=512, R, 1}`（p2 第 4 项=1）；
  - **`p3` 是每 dispatch 的 tile box = `{W=512, 1, 1, 1}`**（行数必须 =1；旧 runner 默认 p3[1]=R 是之前多行乱掉的原因）；
  - `dispatchDim[0] = R`（行数/块数）；`grid` 对 DemoAdd 无效（`.k_info` word1 GridDimEn=0）；`block=512, traversal=0, shared=0x20000`。
  - 必须 `dispatch == R`；dispatch>R 会由 TMA 越界零填充写后续行（坏）。
- `xmnpu_kgraph_run_tma` 支持显式 7 段 `arg=tma:NAME:FMT:GID:P1:P2:P3`（逗号列表）：
  `arg=tma:A:3:0:512,1,1:512,R,1,1:512,1,1,1`。
- `tools/xmnpu_graph_compiler.py` 的 tile op 新增 `len`（元素数，默认 512）：自动
  `R=ceil(len/512)`、buffer 尺寸、TMA 形状与 `dispatch=R`；解释器按 `R*512` 元素计算。
- 真机验证（`tools/test_xmnpu_graph_tile.py` 自动跑）：输入 64KB pattern (16384 f32)，
  5 节点 `tile_add_f32→tile_mul_f32→tile_max_f32`（len=16384, R=32）、`tile_add_u8`（len=16384）、
  `tile_copy_f16`（len=16384, R=16）；graph-launch 1.087–1.474 ms，4 输出 fnv64 全 MATCH：
  y `0a679c42d5850383`、z `47a707c0c2a14b83`、u `613bbeb8fe8d8383`、v `9914a9b8f3bd0383`。
  更大单内核吞吐（kc-tiler 实测）：R=1024 (2MB) 1.375ms；R=4096 (8MB) 2.29ms（稳态 ~1.54ms，≈15GB/s）；
  R=8192 (16MB) 3.59ms。

## 扩展：sub / u8 mul / neg_f32 / abs_f16（lead，2026-12-17 16:18 真机）

- `TILE_OPS` 新增 `sub`（f32/f16 用 `602/600` 同 b4 的 bit22 转成 A-B；u8 用 `602/1a` 整型减）和
  u8 `mul`（`602/0e`，mod256；旧排除已取消），ELF 为 `artifacts/xmnpu/tile/elfs/demo_add_{dt}_{op}.elf`
  （kc-tiler 已生成 18 个：f32/f16/u8 × add/sub/mul/min/max/copy）。
- `OPS` 新增两个数据相关一元内核（改用 kc-asm 的 `asm_alu.elf`，out,in,len ABI）：
  `neg_f32`（`negF32Kernel`，-x）、`abs_f16`（`absF16Kernel`，|x|）。
- 解释器补上对应 numpy 语义（u8 sub/mul 为 mod256）。
- 真机 4 节点混合图（`/tmp/ir_mix.json`：tile_sub_f32、tile_mul_u8、neg_f32、abs_f16；x 为 pattern）：
  graph nodes=4 launch 1.102 ms，4 输出 fnv64 全 MATCH：
  s `bf071ae6b61a4b83`、um `a029366ee8d3e183`、n `c8e8448a8d247783`、a `fa697610c193ef03`。

## 扩展：运行期标量（asm_param.elf）与量化/转换（quant.elf）（lead，2026-12-17 16:51-16:56 真机）

- `OPS` 新增 9 个数据相关 op（全部 out,in,len ABI，除 fma/scale 多参数）：
  - `fma_f32` (`fmaF32Kernel`，scale/bias 为 u32@slot6/7)：`out=round32(round32(in*scale)+bias)`；
  - `scale_f32` (`scaleF32U64Kernel`，scale 为 u64@slot6 低 32 位)：`out=in*scale`；
  - `clamp_fma_f32` (`clampFmaF32Kernel`，scale/bias 同 fma，固定 [0,6])；
  - `f32_to_s32` (`756/0c` rint)、`s32_to_f32` (`758/0b`)、`quant_u8`/`quant_i8`（f32→1B 写
    在 out[4i]，stride-4 稀疏；输出缓冲 `zero` init）、`clamp_s32`（rint→S32 clamp[-32768,32767]）、
    `clamp_f32`（改用 `clampFmaF32Kernel` scale=1,bias=0 实现 clamp[0,6]）。
- 解释器修正：`init="hex:..."` 前缀判断（原来 `== "hex:"` 恒假）。
- 真机混合图（6 节点：quant_u8 / quant_i8 / f32_to_s32→s32_to_f32 / clamp_s32 / clamp_f32；
  输入 13 个 f32：2.5,1.7,-1.5,300,-200,0.4,0.6,256,255,254.5,-2.7,-128,0.5；`--in-file` 注入）：
  graph-launch **1.068 ms**；6 个输出前 52B **与解释器逐字节一致**：
  q8 02000000 02000000 00000000 ff000000 …；qi 02000000 02000000 fe000000 7f000000 …；
  si/cs 02000000 02000000 feffffff 2c010000 …；sf 00000040 00000040 000000c0 00009643 …；
  cf 00002040 9a99d93f 00000000 0000c040 …。
- **坑（实测）**：`tools/xmnpu_quant_ops.py` 的 `recipe_clamp_f32` 在负数（-1.5/-200/-128）上
  max(.,0) 未生效（输出保持原值），原因未定位（同结构 quant_u8 却正常）；图编译器不依赖该配方。

## CVT 家族接入（kc-isa2 kc-cvt-full，asm_cvt.elf；lead 2026-12-17 17:30-17:33 真机）

- 新库 `tools/xmnpu_kernels_cvt.py`（8 内核，4B lane 模型）：`artifacts/xmnpu/kernels/asm_cvt.elf`
  (7280 B md5 66be78d872b464f3ef6cbd03ed146855)：f32ToF16Kernel(744/0c)、f16ToF32Kernel(758/02)、
  f32ToS32Kernel(756/0c)、s32ToF32Kernel(758/0b)、f32ToU32Kernel(754/0c)、u32ToF32Kernel(758/0a)、
  s8ToF32Kernel(758/09)、u8ToF32Kernel(758/08)；均为 out,in,len ABI（4B lane 步长）。
- `OPS` 新增 8 个 `cvt_*`（elem=4；输出缓冲 length*4+4096）；解释器补对应 numpy 语义：
  f32→f16 写低16位并保留高16位输入位型（4B store 读回如 1.0→0x803f3c00），f16→f32 完整 32 位，
  s32/u32↔f32，s8/u8（低字节）→f32（与 quant_u8/i8 的 1B@4i 稀疏布局直接串联）。
- 真机 10 节点 CVT/quant 图（16 个 f32 值：1,-2.5,0.5,100,65504,65536,1e-8,0,-0,3.14159,
  -1.5,1.00048828125,1.0009765625,1e30,0.6,300.7；x 经 --in-file 注入；/data/local/tmp/fsr4_npu/xmnpu/cvt.plan）：
  graph-launch 1.135 ms；输出 y1..y8 前 64B 均与解释器**逐字节一致**（y5/y6 为 u32↔f32 路径）。
- 真机语义修正（754/0c）：**完整 u32 饱和**——65536→0x00010000、1e30→0xffffffff、-2.5→0、
  0.5→0、0.6→1、3.5→4；kc-cvt-f16.md 原文“65536→0（回绕）”与实测不符，已在该文件补注。
  解释器已按 `clip(rint(a),0,4294967295) → uint32` 实现并复核逐字节一致。

## 扩展：elem_affine_f32 / elem_mul_f32 图节点（kc-elem，task-11，2026-12-18）

- `xmnpu_graph_compiler.py` 新增 `ELEM_OPS = ("elem_affine_f32", "elem_mul_f32")`（import `xmnpu_kernels_elem as KE`），与 DENSE_CVT_OPS / STOCK_QUANT_OPS 同级 dispatch；最小 hunk（未碰 kc-asm 的 phase 块）。
- 字段：`elem_affine_f32`: `a`（必需，兼容 `in[0]`）、`b`（可选，缺省→zero buffer `<out>__b`；兼容 `in[1]`）、`out`、`len`（默认 512，N=ceil(len/512)*512）、`ka/kb/bias/lo/hi`（默认 1/0/0/-inf/inf）；`elem_mul_f32`: `a,b,out,len,bias,lo,hi`。语义：`t1=a*ka; t2=b*kb; s=(t1+t2)+bias; y=min(max(s,lo),hi)`（mul：`s=(a*b)+bias`），f32 RNE 无 FMA。
- plan：3 TMA A/B/C = gid 0/1/2（desc `512,1,1:512,R,1,1:512,1,1,1`）+ 3×`arg=u32:0`；extra `block=512 dispatch=R traversal=0 shared=0x20000`；a/b 的生产者→elem 节点加边；buffer 尺寸 `max(4096, N*4)`（out init 0x55，缺省 b zero）。
- ELF：canonical-only 图 → `elem.elf`（预置 5 内核 `artifacts/xmnpu/kernels/elem.elf`，8968 B，md5 `1b531a9c262023c8ed7d2da08d7ee6b0`）；含任一非 canonical 配置 → `elem_<md5(sorted kernel names)[:8]>.elf`（每图，`KE.build_elf_bytes(cfgs)`）。`compile_graph` 新增返回 `elem_configs`/`elem_elf`；helpers `elem_elf_name(ir)` / `elem_elf_bytes(compiled)` / `write_elem_elf(compiled, dir)` / `elem_ref(nd, raw_a, raw_b)`；CLI `--emit-elf DIR`（kgraph_run 的 node 相对 elf 名按 `--elf-dir` 前缀解析，`xmnpu_kgraph_run.cpp:378`；把 elem.elf 或 elem_<hash>.elf push 到该目录即可）。
- interpret：`elem_ref` 独立 numpy 参考；下游 `stock_quant_*` 可接在 elem 后（quant 读 W*R 个元素字节；elem 输出 N 个 f32）。
- 测试：`tools/test_xmnpu_elem_graph.py`（7 例，含 C=16 64x40 i8 残差+ReLU+requant、per-channel 两半 mvec、缺省 b、非 canonical 多内核/去重、tail）：`--local-only` 本地 7/7 PASS。真机 `--verify` 待设备 root 恢复后重跑（详见 notes/xmnpu-elem-kernels.md §7）。

## 扩展：subbuf 别名 / copy2d / gather 偏移分带 / runner 大图门控（kc-conv，task-22，2026-12-18）

- **plan 语法 `subbuf NAME PARENT OFFSET [SIZE]`**（`tools/npu/src/xmnpu_kgraph_run.cpp`）：字节偏移视图；PARENT 必须已声明，SIZE 缺省 `parent.size-offset`，检查 `off(+size)<=parent.size`。runner 中 `Buffer{alias=true, mem=parent.mem, cpu=(u8*)parent.cpu+off, va=parent.va+off}`，不单独分配/释放；节点 out 可是 subbuf，内核按 VA 写父 buffer 子区间（零拷贝）。`plan:` 汇总的 `bufs` 包含别名（320x240：7573+721=8294）。`GC.compile_graph` 新增返回 `aliases`（`(name,parent,off_bytes,size_bytes)` 列表）；解释器不依赖别名，直接在父 buffer 上按 `dst_off` 部分写入。
- **`copy2d` IR**（`tools/xmnpu_graph_compiler.py`）：`{op:"copy2d", dtype:"f16|i8|u8|f32", in:[src], out, rows, copy, src_off, dst_off, src_row, dst_row}`（元素单位；`src_row/dst_row` 默认 `copy`；`src_bytes/out_bytes` 可选）。语义：`for r in range(rows): dst[dst_off+r*dst_row+j] = src[src_off+r*src_row+j], j<copy`。`copy>512` 自动拆 512 元素段：每段 `demo_add_{f16,f32,u8}_copy.elf`（`DemoAddKernel`）节点，`args = tma:src fmt 0, tma:src fmt 1, tma:dst fmt 2, u32:0,u32:0,u32:0`，TMA `P1=(row_stride,rows,1):P2=(row_stride,rows,1,1):P3=(seg_len,1,1,1)`，extra `block=512 dispatch=rows traversal=0 shared=0x20000`；非零 src/dst 偏移用 `subbuf` 别名（`<out>__c<idx>_s<n>_src/dst`）；同 out 多个 copy2d 通过 `copy_last[out]` 串 edge，源 producer 边保证顺序；段间加 prev→next edge。`interpret` 逐行按字节拷（与 f16/u8/f32 元素一致）并检查越界。320x240 全链用 721 个别名、IR 4133 nodes（copy2d 展开后 plan node 行 4441）本地/真机 14/14 0 mismatch。
- **`gather` 偏移/分带**：新增可选 `src_off`/`dst_off`（元素单位，默认 0）；非零时给源/目的生成 subbuf 别名（`<data>__g<idx>_src` / `<out>__g<idx>_dst`）传入 TMA/VA；`gather_last[out]` 把多个写同一 out 的 gather 串成 edge。原因为 stock gather `outer>65535` 时空域回绕（320x240 p0：outer=H*W=76800，设备 flat 行 0..11263 对应 local 行 65536..76799，行 65536..76799 未写）；`add_p0_nodes` 按 `nbands=ceil(H*W/60000)`、`bh=ceil(H/nbands)` 行分带（320x240 为 2 带×120 行，每带 outer=38400，`src_off=r0*W*7`、`dst_off=r0*W*16`；64x40 单带不变）。gather plan 输出 TMA `arg=tma:<out>:<fmt>:0:<inner>,<K>,1:<inner>,<K>,<outer>,1:<inner>,<K>,1,1`，`dispatch=1,1,outer`，`block=32,K,1`。
- **stock gather 的 TMA box 限制（真机探针）**：每 slice（`W=inner,H=K`）必须 `<128KiB`（约 0x20000）；与 outer 无关。实测：`inner=2560,K=60`（153600B）FAIL rc=8 StreamSync=14；`2560,K=64`（163840B）FAIL；`2048,K=60`（122880B）OK；`2560,K=32`（81920B）OK；`2560,K=1/16` OK；`outer=60,D=160,inner=16,K=64` OK。因此 EC `_skip_slice_src` 必须先列后行：旧行优先的 axis=0 全宽 gather `dims=[120,160,16], K=60, inner=2560`（`n3022_p11_n2`）box=153600B 触发 StreamSync=14；列优先后列 gather 每 slice 仅 `cout*2Wc=1024B`（outer=120），行 gather `dims=[120,64,16], axis=0, K=60, inner=2Wc*cout=1024` box=61440B。全 320 IR gather per-slice box 最大 61440B。
- **runner graph inspection 门控**：`tools/npu/src/xmnpu_kgraph_run.cpp` 的 `n*n` 边诊断（`ef/et` 各 `n*n*8B`）对大图爆内存（kc-elem 480x360 fast plan n=11020 → 1.94GB，`graph roots` 后 SIGABRT rc=134）。改为 `if (n <= 4096)` 才枚举 `g_edges`，否则打印 `graph edges skipped (n=... > 4096; n*n inspection too large)` 并直接进入 instantiate/launch。runner 重编产物 `tools/npu/out/xmnpu_kgraph_run`：169,520 B，md5 `b599204f909a4f1197b7897cb2e3992c`（2026-12-18 11:57；`tools/xmnpu_kgraph_test.py` 的 `build()` / `--build`）。
- **runner 批量 IO**：`--in-list FILE`/`--out-list FILE`（每行 `<buffer> <path>`，`#` 注释；仍兼容 `--in-file`/`--out-file`）。`verify_device` 把全部 in 文件打成一个 `inputs.tar` push 后设备端 `tar -xf` 解包（64x40：855 个 in-file；320x240：1880 个 in-file、tar 65,157,120 B），并 push `in_list.txt`/`out_list.txt`。
- 修改文件：`tools/xmnpu_graph_compiler.py`、`tools/npu/src/xmnpu_kgraph_run.cpp`、`tools/xmnpu_fsr402_full.py`（`_combine_column_chunks_nodes`、`_add_body_chunked`、`add_p0_nodes` 分带）、`tools/xmnpu_fsr402_exact_ct2d.py`（`_skip_slice_src` 列先行、chunked CT2D）、`tools/test_xmnpu_fsr402_full.py`。结果与证据详见 `notes/xmnpu-fsr402-full-chain.md` §5.3/§6/§8。

## 扩展：全链泛化 480x360/640x480、GC arena 生命周期复用、runner `--split-nodes`（kc-conv，task-28，2026-12-18）

- **GC `pack_arena`**（`tools/xmnpu_graph_compiler.py:1358`）：`pack_arena(comp, pin_names=(), zero_dedup=True, share_arena=True, strong_edges=True, arena_name="__arena0", zero_name="__zero0", align=4096)`。只改写 `comp["plan"]`（`comp["bufs"]/["nodes"]/["aliases"]` 不变，`GC.interpret` 仍按逻辑 buffer）；在 plan 末尾追加 `comp["arena"]` 统计并写回 `comp["plan"]`。解析 `node` 参数收集引用：`ptr/va/tma` → `p[1]`，**`va5` → `p[2]`**（`arg=va5:HEX:NAME`；漏 va5 会算错生命周期），再合并 `comp["nodes"]` 的 `out` 写入集；按 node 出现顺序算 `first/last/users`（同一 node 多次引用去重）：
  - 被 `pin_names` 固定的 buffer（调用方传 `pass_outs.values() ∪ ir["outputs"]`）原样保留；
  - 非 pinned、`init=out` 且有引用的写入型临时量：按 `[first,last]` 区间 best-fit（`align=4096`）装进单一 `__arena0`；每个复用槽加边 **旧 owner 的所有 `users` → 新 owner 的 `first` 节点**（`strong_edges=True`；只加 `prev_last` 一条边不够——旧 owner 的多个并行读者可能晚于其最后节点，480x360 首次 arena 真机 p04+ 出现 0.26 正确率/读到覆盖值，改强边后 14/14 full 0 mismatch）。若 `share_arena=False` 则不做 out 复用；`strong_edges=False` 保留旧行为对比；
  - 非 pinned、`init=zero` 且从未被节点写入的只读常量（dummy B 等）：去重到 `__zero0`（size=max，offset 0），`zero_dedup=False` 可关；
  - 其它保留原 `buf`；未引用 out 计入 `unref_out`。plan 顺序：保留 buf → `buf __arena0` → `buf __zero0` → arena subbufs → zero subbufs → 原有 subbuf（copy2d/gather 别名）→ nodes → 原有 edges → reuse edges。同时 live 区间重叠会 `SystemExit`。
  - `arena` 统计 keys：`arena_name, arena_size, arena_subbufs, arena_orig_bytes, zero_name, zero_size, zero_subbufs, zero_orig_bytes, zero_written_kept, kept_bufs, kept_bytes, unref_out, unref_out_bytes, reuse_edges, old_plan_bytes, new_plan_bytes, buf_bytes_before, buf_bytes_after` 等（另有 per-buffer assign 细节）；`new_plan_bytes` 记在 `comp["arena"]`。调用点：`evaluate_local_full`（`tools/xmnpu_fsr402_full.py:923`）与 `verify_device`（:1045）均在 `compile_graph` 后执行 `GC.pack_arena(comp, pin_names=set(pass_outs.values()) | set(ir.get("outputs", [])), **(arena_kwargs or {}))`；`verify_device` 的推送/对拍用 arena 后的 plan，`results.json` 记录 `arena` 和 `plan_bytes`（arena 后长度）。
  - 效果（逻辑 buffer → arena 后）：64x40 48.78MB→8.28MB（-83.0%）；320x240 1277.50→83.63MB（-93.5%）；480x360 2906.91→176.94MB（-93.9%）；640x480 5195.29→299.16MB（-94.2%）。plan 文本因 subbuf/额外 edge 增 5%–19%（480 6.11→7.19MB，640 10.30→12.10MB）。离线 960x544 8.97GB→0.512GB、1920x1080 37.97GB→2.06GB（`artifacts/xmnpu/fsr402_full/arena_scale.json`）；960/1080 未真机。
- **runner `--split-nodes N` / `--no-inspect`**（`tools/npu/src/xmnpu_kgraph_run.cpp`）：`midaGraphInstantiate` 在 480x360 exact plan（10785 nodes）与 kc-elem fast（11020 nodes）上 SIGSEGV（rc 139，fault 0x48；arena 后仅 177MB、合成小 buffer 10785 节点可成功，说明是具体图规模/内容边界而非单纯内存）。plan 节点序每 N 个切成一段，每段独立 `g_create/g_add/g_inst/g_launch/stream_sync/dev_sync` 后销毁；段内依赖用本地 index 重映射，跨段依赖跳过（plan 按拓扑序 + 段间 host 同步保证）；edges 仅保留段内两端；`--no-inspect` 跳过 roots/node_type 诊断，`n>4096` 仍跳 n² edge 枚举；`--chain` 可串段内相邻。`verify_device` 对非 64x40/320x240 加 `--split-nodes 3000 --no-inspect`，64/320 保持单段（不传参数）。当前 runner 171,072 B / md5 `2397e51c6ce0a74816c788c504407415`（task-22 旧版 169,520 B / `b599204f909a4f1197b7897cb2e3992c`）。480=4 段、640=7 段实测 14/14 0 mismatch，设备 wall 25.2s/45.6s（test 口径）；跨段 loop 无数据拷贝。
- **全链泛化**：`EC.load_case` 对非 64/320 shape 走通用 `WxH` 路径（`W%8==0 and H%8==0`），优先加载 `artifacts/xmnpu/fsr402_scale/ref_<shape>_seed0.npz`（480/640/960/1080 已生成），否则现跑 `fsr4_ref.run_model`；`build_static_pass_ir` 的 `row_chunked = (shape_name != "64x40")`；`evaluate_local` 对非 64/320 委托 `evaluate_local_full`；`build_full_ir_chunked` 无硬编码 shape，p0/p3/p6 列块 + `copy2d` 拼完整 buffer、p0 gather 分带（`ceil(H*W/60000)` 带）、body row chunked、CT2D row/col chunked 均参数化。产物见 `notes/xmnpu-fsr402-full-chain.md` §9。
- 测试/产物：`tools/test_xmnpu_fsr402_full.py --verify --all` → 全部 PASS（`test_local_320x240_full`、`test_local_480x360`、`test_local_640x480`、`test_device_64x40/320x240/480x360/640x480`）；`results.json` 已含 64/320/320_full/480/640 + arena 统计；`artifacts/xmnpu/fsr402_full/test_verify_all.log`、`verify_all.log`、`arena_scale.json`、`local_480x360.json`、`local_640x480.json`。改动同步 `sdk/xmnpu`（tools、npu/src、out、notes、artifacts/xmnpu/fsr402_full）。

## 补充：M1 大 plan 再确认与 E2E 自动分段规则（kc-ir，2026-12-22 00:52）

- **再确认**：`mobilenetv2` 新 plan `04a6102f…`（11,380 node / 13,179 edge / 2,726 buf / 16,912 subbuf / 6,862,858 B）单段在 `midaGraphInstantiate` 内 SIGSEGV rc=139、fault 0x48（stderr 在 `instantiate: graph nodes=11380 (segment 0..11379)` 后；`/tmp/xmnpu_m1_queue_0036/mobilenetv2/device_20261222_003903/report.json` 的 `checks.staging.runner_args` **不含** `--split-nodes`）。与 FSR4 fast 480×360 的 compiled 7081 节点 OK / 7082 节点 FAIL（argbytes 1,622,452→1,622,560）和 exact 480×360 10,785 node 前缀 ~7,950 OK / ~7,990 FAIL 同一边界；不是 kernel/ELF/参数特例，也非纯内存（arena 后 177 MB；合成小 buffer 10,785 节点可行）。
- **经验阈值**：libxnumd/libxnu 单次 `midaGraphInstantiate` 建议 ≤7000 编译后节点（~1.62 MB kernel-arg bytes）；runner 分片 `--split-nodes 3000 --no-inspect` 是已验证的安全做法（FSR4 480=4 段、640=7 段、960=12 段真机 PASS）。
- **E2E 自动分段（`tools/xmnpu_e2e_model.py` staging，lead 2026-12-22 00:48）**：`plan_node_count > 4096` 时自动向 runner 追加 `--split-nodes 3000 --no-inspect`，并在 staging/manifest 记录 `plan_node_count`、`split_nodes`；`<=4096` 保持单段。回归用例 `tools/test_xmnpu_e2e_model.py::test_staging_splits_large_plan_for_instantiate_limit`（lid 26/26 PASS）。已有小节确认分段语义：每段独立 `g_create/g_add/g_inst/g_launch/stream_sync/dev_sync/destroy`，段内依赖 remap，跨段依赖按 plan 拓扑序 + host 同步满足，buffer 全局分配、跨段保留。
- **受影响计划**：`densenet121` 8,042 node、`tinyyolov2` 9,916 node、`mobilenetv2` 11,380 node（均 >4096 → 自动 split）；`squeezenet11` 2,176、`resnet18_v2` 3,242（单段）；guard 侧仅建议 INFO/warning（`plan` 节点数超限提示将自动 split），**不要**加 hard error（分段是合法执行方式）。
