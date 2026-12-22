# FSR4 4.0.2 全链 14-pass 真 exact 路线（task-19 / task-22 / task-28 / task-33）

状态（2026-12-18，task-33 更新）：**64x40、320x240、480x360、640x480、960x544 单图均为 14/14 pass 本地 + 真机逐字节 0 mismatch（设备输出 == host == fsr4_ref）。320x240 起通过 `copy2d`（512 元素分段 strided copy）+ `subbuf` 别名（写父 buffer 子区间）+ gather 偏移/行分带 + EC skip gather 列先行拼成单图（§6）；480x360/640x480/960x544 通过泛化 chunked 构建 + `GC.pack_arena` 生命周期复用 + runner `--split-nodes 3000` 多段发射实现（§9/§10）。1920x1080 仅完成离线 compile-only 可行性统计（2.06GB arena、plan 116.5MB、62 段；未真机、未全量 interpret），见 §10。**

交付：
- `tools/xmnpu_fsr402_full.py`（全链 IR 构建、列分块/相位打包、本地 interpret 对拍、真机 verify、arena 统计）
- `tools/test_xmnpu_fsr402_full.py`（默认本地 + compile-only 64；`--all` 加本地 480/640/960；`--verify` 跑 64/320/480/640/960 单图真机；`--offline` 跑 1080p compile-only 统计）
- `notes/xmnpu-fsr402-full-chain.md`（本文件）
- `artifacts/xmnpu/fsr402_full/results.json`、`local_480x360.json`、`local_640x480.json`、`local_960x544.json`、`device_960x544.json`、`offline_stats.json`、`arena_scale.json`、日志 `local_960x544.log`/`verify_960x544.log`/`compile_only_960x544.log`/`compile_only_1080p.log`/`test_default_t33.log`/`local_480_640_regress.log`/`test_960_offline.log`、`tmp/<shape>/`（plan/ELF/in-file/out 文件）

依赖模块（不改其主文件，只调用）：`tools/xmnpu_fsr402_body_e2e.py`（body 8 pass：p1,p2,p4,p5,p7,p8,p10,p12）、`tools/xmnpu_fsr402_exact_ct2d.py`（CT2D p9,p11,p13）、`tools/xmnpu_fsr402_exact_conv.py`（exactconv 规格/ELF/几何）、`tools/xmnpu_fsr402_exact_phase.py`（phase_deint）、`tools/xmnpu_graph_compiler.py`（GC.compile_graph / GC.interpret / elem/phase ELF）、`tools/fsr4/fsr4_ref.py`（精确参考）。

---

## 1. 14 个 pass 的衔接

`build_full_ir` 按 0..13 顺序接线（单个 IR），数据流（NHWC，H=图像高，W=图像宽）：

| pass | op（模型） | 输入来自 | 输出 shape（H×W×C） | full.py 中的实现 |
|---|---|---|---|---|
| 0 | p0 f16 2×2s2 conv（C=7/16→16） | 模型输入 x（f16） | (H/2, W/2, 16) i8 | 自定义 `add_p0_nodes`：gather 7→16 + phase_deint + exactconv f16×f16 (phases=4,bias) + elem scale 1/out_scale + stock_quant |
| 1 | convnext block（1×1/3×3 i8） | p0 | (H/2, W/2, 16) i8 | `BE.build_body_ir(pass=1)` |
| 2 | convnext block | p1 | (H/2, W/2, 16) i8 | `BE.build_body_ir(pass=2)` → 同时是 p11 的 skip |
| 3 | p3 i8 2×2s2 conv（16→32） | p2 | (H/4, W/4, 32) i8 | 自定义 `add_p36_nodes(pass=3)`：dense_s8_f16 + phase_deint + exactconv f16×s8 (phases=4,bias,post_scale=in_scale,w_scale) + elem_mul(1/quantScale) + stock_quant |
| 4 | fasternet block | p3 | (H/4, W/4, 32) i8 | `BE.build_body_ir(pass=4)` |
| 5 | fasternet block | p4 | (H/4, W/4, 32) i8 | `BE.build_body_ir(pass=5)` → 同时是 p9 的 skip |
| 6 | p6 i8 2×2s2 conv（32→64） | p5 | (H/8, W/8, 64) i8 | 自定义 `add_p36_nodes(pass=6)`：dense_s8_f16 + phase_deint + 2 个 exactconv（各 phases=2：phase_base 0/2）+ tile_add_f32 + elem_affine(w_scale) + elem_affine(in_scale,bias) + elem_mul(1/quantScale) + stock_quant |
| 7 | convnext block | p6 | (H/8, W/8, 64) i8 | `BE.build_body_ir(pass=7)` |
| 8 | convnext block | p7 | (H/8, W/8, 64) i8 | `BE.build_body_ir(pass=8)` |
| 9 | fasternet CT2D block（含 skip） | p8 + skip p5 | (H/4, W/4, 32) i8 | `EC.build_pass_ir(pass=9, x_name=cur, skip_name=pass5)` |
| 10 | convnext block | p9 | (H/4, W/4, 32) i8 | `BE.build_body_ir(pass=10)` |
| 11 | fasternet CT2D block（含 skip） | p10 + skip p2 | (H/2, W/2, 16) i8 | `EC.build_pass_ir(pass=11, x_name=cur, skip_name=pass2)` |
| 12 | convnext block | p11 | (H/2, W/2, 16) i8 | `BE.build_body_ir(pass=12)` |
| 13 | convnext CT2D block | p12 | (H, W, 8) f16 | `EC.build_pass_ir(pass=13, x_name=cur, skip_name=None)` |

`_merge_ir` 在把子 IR 合入主图时给所有 buffer 加 `pNN` 前缀避免名字冲突；`_rewire(ir, "x", cur)` 把子图输入接到上游 buffer。`_add_ct2d` 会删掉 `meta["external_inputs"]`（EC 为了复用 `build_pass_ir` 放的外部输入占位），直接用上游 buffer 名。

`pass_outs[i]` 记录每个 pass 在 IR 中的输出 buffer 名（用于真机对拍）：

```
p0_y, p01_q_p01106, p02_q_p02106, p3_y, p04_q_p04142, p05_q_p05141,
p6_y, p07_q_p07247, p08_q_p08247, p09_n11, p10_q_p10142, p11_n11,
p12_q_p12106, p13_n7
```

（名字后缀来自 BE/EC 内部 buffer 命名，随模块版本可能变化；脚本自动从 IR 读取。）

## 2. 单图 vs 逐 pass 分段

- **64x40：单图**（`evaluate_local("64x40")` / `verify_device("64x40")`）。所有 pass 在一个 plan 中；p0/p3/p6 都是单列块（`column_chunks` 返回 1 个 chunk），body/CT2D 也不需要 row/col 分块。
- **320x240/480x360/640x480/960x544：单图 chunked**（`evaluate_local_full(shape)` / `verify_device(shape)` 走 `build_full_ir_chunked`；480/640/960 真机自动加 `--split-nodes 3000 --no-inspect`）。`evaluate_local("320x240")` 仍保留逐 pass 静态链（`build_static_pass_ir`），用于分块语义对拍；`evaluate_local` 对 480/640/960 只做本地（main 的 `--verify` 用于真机）。1920x1080 只走编译统计，不运行/不上设备（§10）。
  - p0/p3/p6：按 `column_chunks` 做**列分块**（每块一个 exactconv 输出，`_combine_column_chunks_nodes` 用 `copy2d` 把 valid 列写入父 buffer 的 NHWC 行 stride 位置）。
  - p1/p2/p4/p5/p7/p8/p10/p12：`_add_body_chunked` 调 `BE.build_cnb_chunked_ir` / `BE.build_fnb_chunked_ir` 的**行分块**，每 chunk 输出用 `copy2d` 写入父 buffer 的 `r0*W*C` 偏移。
  - p9/p11/p13：`build_ct2d_chunked_ir` 用 `EC` 的行/列分块（含 skip）；exactconv/CT2D 输出同样经 `copy2d` 拼到父 buffer。
  - 所有 chunk 的父 buffer 由 `copy2d`（`subbuf` 别名 + `demo_add_*_copy.elf`）合并；320x240 单图本地与真机均 14/14 pass 0 mismatch（§5.3）；480x360/640x480 见 §9。
- 为什么 64x40 不需要分块、320x240 需要：phase_deint 限制 `W*C <= 2048`（f16），gather K 上限 64（stock gather `K<=64`），exactconv 几何要求 `n_pix % R == 0`（`R = 512/OC`）。64x40 的 p0 输入 W*C=64*16=1024，p3=32*16=512，p6=16*32=512 都 ≤2048 且 `n_pix` 整除；320x240 的 p0 W*C=320*16=5120>2048，必须切 W。

## 3. 相位打包（p0/p3/p6，全设备数据）

### 3.1 p0（f16 输入，C=7→16）

1. `gather` f16：dims=[H*W, 7, 1]，axis=1，K=16，idx=[0,1,2,3,4,5,6,0,...] → f16 `(H,W,16)`，ch7..15 填 ch0（权重 ch7..15 为 0，不影响结果）。**不依赖 host 预打包**。`H*W>65535` 时 stock gather 的 outer 回绕，`add_p0_nodes` 按行分带（每带 outer≤60000；320x240 为 2 带×120 行，480x360 为 3 带×120 行，640x480 为 6 带×80 行，`src_off=r0*W*7`、`dst_off=r0*W*16`）；64x40 单带不变（详见 §6/§9）。
2. 对每个列块 `(c0,c1,wc_pad)`：
   - 若整 W 单块且无 pad：`phase_deint_f16(x16, H, W, C=16)` → A `[4][H/2][W/2][16]`（按 phase 外维连续）。
   - 否则：先 `gather` f16 dims=[H, W, 16]，axis=1，K=wc_pad，idx=`[c0..c1-1] + [0]*(wc_pad-(c1-c0))`（越界/填充列重复列 0）；再 `phase_deint_f16(xc, H, wc_pad, C=16)`。
3. 权重 `w16` 为 `[OC=16][ky=2][kx=2][C=16]`（模型权重 `[16,2,2,7]` 的通道 pad 到 16）；相位权重 `w_ph[g] = w16[:, ky, kx, :].T`，g=ky*2+kx，形状 `[C=16, OC=16]`（C 连续）。`EO.pack_b` 打包 4 相位；exactconv spec：`in_kind=f16, w_kind=f16, out_kind=f32, C=16, OC=16, phases=4, bias=True`，`post_scale=1`。`n_pix=(H/2)*(wc_pad/2)`。
4. `exactconv` → s（f32，已含 bias，2×2 四相位和）→ `elem_affine_f32`（ka=float32(1/out_scale)）→ `stock_quant_f32_i8`（W=16,R=n_pix,scale=1,zp=0）→ y i8（f32 输入 scale=1 时即 RNE+clamp）。

### 3.2 p3（i8 输入，C=16→32）

1. `dense_s8_f16(x, H*W*C)` → xf f16；gather 7→16 概念同样适用于 pad，但 p3 的 C 已经是 16（p2 输出），无需通道 gather。
2. 相位抽取同 p0（整块 `phase_deint_f16` 或列 gather + `phase_deint_f16`，C=16）。
3. 权重 `[OC=32][ky][kx][C=16]`，`w_ph[g]=w[:,ky,kx,:].T`；exactconv spec3：`in_kind=f16, w_kind=s8, out_kind=f32, C=16, OC=32, phases=4, bias=True, post_scale=float(in_scale), w_scale=float(w_scale)`（注意模型 4.0.2 p3 的参考顺序：`acc*w_scale*in_scale + bias`，由 exactconv 的 post_scale+w_scale 实现）。`EO.pack_b` 4 相位 + f16 bias 转 f32。
4. 结果 `s` → `elem_mul_f32(mvec)`（mvec = 1/quantOutputScale，前 16 ch 用 scale0、后 16 ch 用 scale1，tile 到 `N=ceil(L/512)*512`）→ `stock_quant_f32_i8(W=32,R=n_pix)`。

### 3.3 p6（i8 输入，C=32→64，R=8）

1. `dense_s8_f16(x,H*W*C)`；相位抽取（C=32）。
2. p6 的 4 相位的权重 scale 相同，但参考精确顺序需要 `acc_i32 * w_scale * in_scale + bias`（f32 舍入点位与 p3 不同：`tile_add_f32` 后再 `elem_affine`）。因此拆成两个 `exactconv`（各 `phases=2`，`phase_base=0` / `phase_base=2`，`w_scale=wsc`，无 bias，`post_scale=1`），再 `tile_add_f32` 相加；随后：
   - `elem_affine_f32(ka=wsc)`（w_scale 乘）
   - `elem_affine_f32(ka=isc, kb=1.0, bias=bias6)`（in_scale 乘 + bias f32；bias 值放在 b 输入 buffer 的前 L 位置，tile 到 N）
   - `elem_mul_f32(mvec)`（1/quantOutputScale0/1，各 32 ch）
   - `stock_quant_f32_i8(W=64,R=n_pix)`
3. `exact_phase_f16s8.elf`：由 `EO.build_elf_bytes([spec3, spa, spb])` 生成（p3 的 1 个 spec + p6 的 2 个 spec）；exactconv node 用 `"elf": "exact_phase_f16s8.elf"`；`verify_device` 在 `tmp/<shape>/` 写入并 push。

### 3.4 列分块与 padding 数学（`column_chunks(H,W,C,OC,max_w=64)`）

- `Hp = H//2`（输出行数），`R = 512//OC`（exactconv 排布粒度；OC=16→R=32，OC=32→R=16，OC=64→R=8）。
- 每块输出 `n_pix = Hp * (wc_pad//2)`；需要 `n_pix % R == 0` → `wc_pad/2` 必须是 `R / gcd(Hp,R)` 的倍数。
- `step = 2 * (R // gcd(Hp,R))`；`wc_pad` 取 `min(max_w, 2048//C)` 向下取整到 `step` 的倍数（`max_w=64`，即 gather K 上限 64）。
- 从 c=0 按 `wmax` 切，最后一块 `rem<wmax` 时 `wc_pad = ceil(rem/step)*step`（不得 >wmax）；padding 列在 gather 时重复列 0；`phase_deint` 在 padded W 上做；exactconv 输出形状 `(Hp, wc_pad/2, OC)`，`combine_column_chunks` 只取每块 `valid_w=(c1-c0)//2` 列拼接。
- 例：64x40 全部单块（p0 W=64,C=16,OC=16：Hp=20,R=32,step=32? `gcd(20,32)=4`, `R/4=8`, `step=16`；wmax=min(64,2048/16=128)->64 向下到 16 =64；W=64→单块 wc_pad=64，n_pix=20*32=640 =20*32 ✓）。
- 例 320x240：
  - p0 输入 (240,320,16), OC=16：Hp=120,R=32,gcd=8,step=8,wmax=64 → 5 块，各 wc_pad=64（c1=64,128,192,256,320）。
  - p3 输入 (120,160,16), OC=32：Hp=60,R=16,gcd=4,step=8,wmax=64 → 3 块 [0,64,64],[64,128,64],[128,160,32]（最后 rem=32，wc_pad=32）。
  - p6 输入 (60,80,32), OC=64：Hp=30,R=8,gcd=2,step=8,wmax=64 → 2 块 [0,64,64],[64,80,16]。
- 更大 shape 的列块（`column_chunks` 参数化，无硬编码）：
  - 480x360：p0 输入 (360,480,C=7) → 8 块（7×64 + 32）；p3 输入 (180,240,C=16) → 4 块（3×64 + 48）；p6 输入 (90,120,C=32) → 2 块（[0,64,64]、[64,120,wc_pad=64] 多 pad 8 列，valid 56）。
  - 640x480：p0 输入 (480,640,C=7) → 10×64；p3 输入 (240,320,C=16) → 5×64；p6 输入 (120,160,C=32) → 3 块（[0,64,64]、[64,128,64]、[128,160,32]）。
- **480x360 p6（kc-elem task-20 发现）**：输入 (90,120,32), OC=64：Hp=45,R=8,gcd=1,step=16,wmax=64；W=120 → chunks [0,64,64] 与 [64,120,wc_pad=64]（rem=56 → ceil(56/16)*16=64，**多 pad 8 列**，valid_w=28），两块 n_pix 均为 45*32=1440（%8=0）。`test_p6_480x360` 验证：图输出与 numpy 参考 **0/172800 mismatch**；`test_chunk_geometry` 覆盖 64x40/320x240/480x360 共 9 组几何。
- 若未来出现 `wmax < step`（极端 C/OC/H 组合）`column_chunks` 会抛错；可降低 max_w 或扩展 phase_deint/gather 限制作进一步分块（当前形状均满足）。

## 4. 单图构成与资源统计（64x40）

来自 `artifacts/xmnpu/fsr402_full/results.json` 与 `tmp/64x40/plan.xkg`：

| 项 | 值 |
|---|---|
| pass 数 | 14（全部 0 mismatch） |
| IR nodes | 1897（plan node 行数同为 1897；64x40 无 copy2d 展开） |
| plan 输入 `in-file` 数 | plan `buf ... in` 855 个（x + 各层权重/偏置/scale/mvec；plan 不嵌入 hex，见 §7；`ir["inputs"]` 66 是构建入参计数，不是 in-file 数） |
| plan 大小 | 逻辑 1,094,747 B（7,763 行）；arena 后设备 plan 1,304,957 B（新增 subbuf/复用 edge） |
| plan buffer 数 / 总大小 / 最大 buffer | 未复用 3509 个 / 48.78 MB（各 buffer size 之和，含每输入/权重 +4096B tail）；arena 后 8.3 MB（arena 1.1 MB / 1883 subbufs + kept 7.1 MB / 869 bufs + zero 0.1 MB / 757 ro；edges+3946）/ 最大 buffer 86,016 B（`p13_n3`） |
| 生成 ELF | `elem_072e8e87.elf` 188,064 B；`phase_453626fd.elf` 9,016 B；`exact_phase_f16s8.elf` 22,824 B |
| 预置 ELF（11 个中其余 8 个） | `exactconv.elf` 40,496；`exact_ct2d.elf` 15,448；`dense_cvt.elf` 9,200；`quant.elf` 35,024；`convSplitHW.elf` 5,168；`elf30_gatherFloat.elf` 23,832；`demo_add_f16_add.elf` 2,600；`demo_add_f32_add.elf` 2,600 |
| ELF 总计（64x40 实际用到的 11 个） | 354,272 B |
| 设备目录 | `/data/local/tmp/fsr4_npu/xmnpu/fsr402_full/64x40`（runner push 到 `/data/local/tmp/fsr4_npu/xmnpu/fsr402_full/xmnpu_kgraph_run`，**task-28 当前 171,072 B，md5 `2397e51c6ce0a74816c788c504407415`**；task-22 版本为 169,520 B / `b599204f909a4f1197b7897cb2e3992c`；plan/ELF/inputs.tar/out 由脚本 push/pull） |

各 pass buffer 输出名（真机 verify 用于逐 pass 比对）：见 §1 末尾列表；每 pass 输出文件大小由 shape 决定（如 p0 10,240 B、p13 20,480 B）。

**耗时**：真机 `verify_device` 计时 `t0` 在 **adb push plan/ELF/inputs.tar 并解包、push in_list/out_list 全部完成之后**、在 `adb shell "su -c { flock ...; cd ...; xmnpu_kgraph_run ...; }"` 之前开始，到该 shell 命令返回（runner 进程退出）结束；**不包含 adb push（64x40: plan 1.09MB + ELF 354KB + 855 个小 in-file 打包的 inputs.tar；320x240: plan 2.54MB + ELF 362KB + 65,157,120B inputs.tar）、不包含 adb pull 14 个输出文件、不包含本地 GC.interpret 对拍**。实测 64x40：**2.1 s**（首跑）/ **2.4–2.6 s**（--verify 复跑，含 flock 等待时可能略高，最新一次 2.6s）；该时间包含 flock 获取、runner 启动、11 个 ELF 的 midaModuleLoad、图 instantiate、1897 节点执行、写出 14 个 `--out-file`（runner 内写盘）。若测端到端墙钟含 push/pull/解包，需要再加数秒（本次未单独测，待真机 profile 分解）。

## 5. 结果

### 5.1 64x40 单图

- 本地 `GC.interpret`：14/14 pass `element_mismatch=0 / bytes=0`；final（p13）fnv64 = `c2e8670c422a5b89`，与 `fsr4_ref.run_model` 一致。
- 真机（flock 串行，`tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py --verify`）：
  - 14/14 pass `mismatch=0` 且 `dev_vs_host=0`、`maxabs=0`；final fnv = `c2e8670c422a5b89`；`all_zero=True`；nodes=1897 plan=1,094,747B；最新耗时 2.6s（test 输出；results.json 复跑 4.0s，受 flock/设备状态波动；见 §4 计时口径）。
  - 逐 pass device fnv：p00 `8664452f5d5bef0c`, p01 `99701bc99b92d64c`, p02 `ca852f3b85d16be3`, p03 `8ec1f7883c2bc4e3`, p04 `b485eaecc0cd57f8`, p05 `5a25322f27857bc6`, p06 `a5a1a04c75e52a31`, p07 `4d206f30cf303515`, p08 `6ae54f3e91d70bde`, p09 `70b674084841d969`, p10 `125ccef42a278b89`, p11 `3f821134a9c1a9c4`, p12 `53ce187e673fe81a`, p13 `c2e8670c422a5b89`。
  - 手动执行（脚本自动生成，复现用）：
    ```
    adb -s 192.168.233.158:5555 shell 'su -c "{ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu/fsr402_full/64x40 && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 timeout 600 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. --in-file x:x.bin ... --out-file p13_n7:out_p13.bin; } 0< /data/local/tmp/fsr4_npu/.devlock"'
    ```
    实际 `verify_device` 使用批量形式：`--plan plan.xkg --elf-dir .. --in-list in_list.txt --out-list out_list.txt`（`in_list.txt` 855 行，`out_list.txt` 14 行；runner 仍兼容逐项 `--in-file`/`--out-file`）。in-file 由 `inputs.tar` 一次 push 并在设备端 `tar -xf` 解包。

### 5.2 320x240 逐 pass 静态链（本地）

- `tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --local-only --shape 320x240`：14/14 pass 0 mismatch，final fnv `df2f33b7d7790e7f`，`all_zero=True`。
- 各 pass 节点数/chunk 数（results.json）：

| pass | nodes | chunk 输出 | 元素总数 | mismatch |
|---|---|---|---|---|
| p0 | 27 | chunks=5 | 307,200 | 0 |
| p1 | 440 | chunks=4 | 307,200 | 0 |
| p2 | 440 | chunks=4 | 307,200 | 0 |
| p3 | 16 | chunks=3 | 153,600 | 0 |
| p4 | 274 | chunks=2 | 153,600 | 0 |
| p5 | 274 | chunks=2 | 153,600 | 0 |
| p6 | 19 | chunks=2 | 76,800 | 0 |
| p7 | 299 | row chunks | 76,800 | 0 |
| p8 | 299 | row chunks | 76,800 | 0 |
| p9 | 317 | chunks=2 | 153,600 | 0 |
| p10 | 274 | chunks=2 | 153,600 | 0 |
| p11 | 328 | chunks=6 | 307,200 | 0 |
| p12 | 440 | chunks=4 | 307,200 | 0 |
| p13 | 560 | chunks=20 | 614,400 | 0 |

（p0/p3/p6 为列分块；p1..p12 body 为行分块；p9/p11/p13 为 EC 的行/列分块；均在 host 拼接后与 ref 比对。）

### 5.3 320x240 单图（chunked，copy2d + subbuf 别名）

- 本地 `evaluate_local_full("320x240")` / `tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py`：
  - `mode=single-graph-chunked`，IR nodes=4133，inputs（构建入参）=188，plan=2,536,626 B（18,135 行），aliases=721，`all_zero=True`，final fnv `df2f33b7d7790e7f`（与逐 pass 参考相同）。
- 资源（来自写入的 plan 与 runner 日志）：
  - plan 行：`buf` 7573 + `subbuf` 721 + `node` 4441 + `edge` 5399（另 1 行注释）；plan node 行 4441 比 IR nodes 4133 多，是 copy2d 对 `copy>512` 元素（如 p13 combine）自动分段展开。
  - runner `plan:` 汇总 `nodes=4441 edges=5399 bufs=8294`（=7573 buf + 721 alias）；comp bufs 7573 个，总 buffer 大小 **1277.50 MB**（各 buffer size 之和，含每输入/权重 +4096 tail，最大单 buffer `p0_x16`=2,461,696 B）；subbuf 别名总 size 101.40 MB，不另分配。
  - plan 输入 `buf ... in` **1880 个**（`inputs.tar` 65,157,120 B；`in_list.txt` 1880 行），out 14 个 pass 输出（`out_list.txt` 14 行）。
  - ELF 共 13 个、362,136 B：基础/预置 11 个（162,392 B，含 `exact_phase_f16s8.elf` 22,824、`exactconv.elf` 40,496、`exact_ct2d.elf` 15,448、`quant.elf` 35,024、`convSplitHW.elf` 5,168、`dense_cvt.elf` 9,200、`elf30_gatherFloat.elf` 23,832、`demo_add_f16_add.elf` 2,600、`demo_add_f32_add.elf` 2,600、`demo_add_f16_copy.elf` 2,600、`demo_add_u8_copy.elf` 2,600）+ 生成 `elem_072e8e87.elf` 188,064 B + `phase_6d239b11.elf` 11,680 B。
- 真机（`--verify`，2026-12-18 最新一次）：
  - 14/14 pass `mismatch=0 / dev_vs_host=0 / maxabs=0`，`all_zero=True`，final fnv `df2f33b7d7790e7f`；verify_device 计时 **15.8–16.1 s**（口径见 §4，不含 push/pull/解包/本地对拍；test 输出 15.8s，results.json 复跑 16.1s，受 flock/设备状态波动）。
  - runner `device.log`：`midaGraphInstantiate -> 0 (977.269 ms)`、`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (344.240 ms)`、`graph-launch nodes=4441 iters=1 avg=344.240 ms`；`graph roots(1) rc=0: n0_p0_x16`；`graph edges skipped (n=4441 > 4096; n*n inspection too large)`。
  - 逐 pass device fnv：p00 `34d8fb201e44ca4d`、p01 `e347524dfad6c2af`、p02 `9038ad843f6bc7c3`、p03 `aff7abfad317e49f`、p04 `7934c1ed94762833`、p05 `6ff4047a5ab2a52b`、p06 `07f6b158ba5f7b90`、p07 `eb46c986fe943af7`、p08 `0dd3da45bbef876d`、p09 `26c2a922ac9161fe`、p10 `cf5ac5e0932a59a7`、p11 `4abfc3ead2f5cac0`、p12 `ef4028c27a7da216`、p13 `df2f33b7d7790e7f`（均与 host/ref 一致）。
  - `artifacts/xmnpu/fsr402_full/results.json` 已刷新：`64x40`（single-graph + device）、`320x240`（per-pass-static + device 单图 4133 nodes）、`320x240_full`（single-graph-chunked + device，mode/nodes=4133/inputs=188/plan_bytes=2536626/aliases=721/all_zero/final_bits）。

### 5.4 测试

`tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py --verify --all` → PASS（2026-12-18 13:45，task-28 最终回归）：
```
test_chunk_geometry: OK (9 shapes)
test_p6_480x360: OK (padded chunks, 0/172800 mismatch)
test_local_64x40: OK (14/14 pass 0 mismatch, bits=c2e8670c422a5b89)
test_local_320x240: OK (14/14 pass 0 mismatch, per-pass bits=df2f33b7d7790e7f)
test_local_320x240_full: OK (single chunked graph, nodes=4133 inputs=188 plan=2536626B aliases=721 arena_total=83.6MB bits=df2f33b7d7790e7f)
test_local_480x360: OK (nodes=9553 plan=6108905B arena_total=176.9MB edges=19473 bits=6086b5ead78cade0)
test_local_640x480: OK (nodes=15718 plan=10295389B arena_total=299.2MB edges=32110 bits=1db8b9e6f479922f)
test_device_64x40: OK (14/14 pass device == host == ref, 1.9s)
test_device_320x240: OK (14/14 pass device == host == ref, 10.6s)
test_device_480x360: OK (14/14 pass device == host == ref, arena=176.9MB, 25.2s)
test_device_640x480: OK (14/14 pass device == host == ref, arena=299.2MB, 45.6s)
ALL TESTS PASSED
```
`--verify` 现在跑 64/320/480/640 四个设备测试；`--all` 加本地 480/640（也包含在 `--verify` 前的本地检查）。`test_local_64x40` 断言 nodes=1897、inputs=66、plan_bytes=1094747；`test_local_320x240_full` 断言 mode=`single-graph-chunked`、all_zero、final bits=`df2f33b7d7790e7f`、aliases>0；480/640 本地测试还断言 arena_size/kept_bytes/zero_size/buf_bytes_after/reuse_edges（见 §9）；各真机测试断言每个 pass 的 `device_vs_host_elems==0` 与 arena 统计。runner 源码改动后需重编（`tools/xmnpu_kgraph_test.py` 的 `build()`）。

## 6. 320x240 设备执行：原语与实现（task-22，已通过）

### 6.1 新增/扩展的图编译器与 runner 原语

1. **runner `subbuf NAME PARENT OFFSET [SIZE]`**（`tools/npu/src/xmnpu_kgraph_run.cpp`）：在 plan 里声明父 buffer 的子区间视图（别名）。`Buffer{mem=parent.mem, cpu=(u8*)parent.cpu+off, va=parent.va+off, size=..., init=0, alias=true}`；不单独分配/释放，不能重复名，要求 `off(+size)<=parent.size`。节点 out 可以是 subbuf，于是内核直接把 VA 写进父 buffer 的指定字节区间（零拷贝）。runner 汇总的 `bufs` 数包含别名（320x240：7573+721=8294）；设备 alloc 只发生在父 buffer。
2. **GC `copy2d`**（`tools/xmnpu_graph_compiler.py`）：2D strided copy，复用 `demo_add_{f16,f32,u8}_copy.elf`（`DemoAddKernel`）。IR：`{op:"copy2d", dtype:"f16|i8|u8|f32", in:[src], out, rows, copy, src_off, dst_off, src_row, dst_row}`（元素单位；`src_row/dst_row` 行 stride，默认 `copy`；缺省 `src_bytes/out_bytes` 自动按需扩展 buffer）。语义 `for r in rows: dst[dst_off+r*dst_row+j]=src[src_off+r*src_row+j], j<copy`。`copy>512` 元素会自动拆成 512 元素段（每段 3 个 TMA：`tma:src fmt 0/1` + `tma:dst fmt 2`，TMA P1/P2 W=行 stride、P3 W=段宽；extra `block=512 dispatch=rows traversal=0 shared=0x20000`；段间加 edge）；非零段的 src/dst 偏移用 `subbuf` 别名（`<out>__c<idx>_s<n>_dst` 等）；同一 out 多个 copy2d 会通过 `copy_last[out]` 链接先后 edge，producer 边确保源就绪。`GC.interpret` 按字节逐行执行同一语义（`_getbuf` 返回父 buffer，按 `dst_off` 部分写入，不覆盖其他区域）。
3. **GC `gather` 扩展 `src_off`/`dst_off`**（元素单位）：用于把大 gather 拆成多带写进同一输出 buffer（p0 `H*W>65535` 场景）或同一 kernel 写父 buffer 不同偏移；实现给源/目的加 subbuf 别名（`<data>__g<idx>_src` / `<out>__g<idx>_dst`），并用 `gather_last[out]` 把多个写同一 out 的 gather 串成依赖；输出 buffer 由 `add_buf(out,...,"out")` 声明，`interpret` 按 `dst_off*bpp` 写入。
4. **EC `_skip_slice_src` 列先行**（`tools/xmnpu_fsr402_exact_ct2d.py`）：p9/p11 skip 的 `[2h,2w,cout]` → chunk `[2hc,2Wc,cout]` 不再先 axis=0 行 gather 再 axis=1 列 gather，而是**先列后行**（先 axis=1 K=2Wc，再 axis=0 K=2hc）。语义上切片可交换、输出一致；目的是让 stock gather 的 per-slice TMA box 满足 `<128KiB`（见 §6.2）。
5. **runner 大图 inspection 门控**（`tools/npu/src/xmnpu_kgraph_run.cpp`）：原 graph inspection 会分配 `ef/et` 两个 `n*n` 指针数组并调用 `g_edges(..., en=n*n)`；大图（kc-elem 480x360 fast plan n=11020 → 2×121,440,400×8B≈1.94GB）在 `graph roots` 后 `SIGABRT rc=134`。现改为 `if (n <= 4096)` 才做边枚举，`n>4096` 打印 `graph edges skipped (n=... > 4096; n*n inspection too large)`；roots/node_type 等 O(n) 信息保留（64x40 n=1897 仍打印完整边诊断）。task-28 进一步加入 `--split-nodes N`（每段 instantiate+launch，规避 midaGraphInstantiate ~8000 nodes 的 SIGSEGV）与 `--no-inspect`；当前 runner 171,072 B / md5 `2397e51c6ce0a74816c788c504407415`（§9）。
6. **runner 批量 `--in-list`/`--out-list`**：每行 `<buffer> <path>`（`#` 注释允许；仍保留 `--in-file`/`--out-file`）；`verify_device` 把全部 in 文件打成一个 `inputs.tar` push 到设备后 `cd 设备目录 && tar -xf inputs.tar && rm inputs.tar`，并 push `in_list.txt`/`out_list.txt`。320x240：in 1880 个（tar 65,157,120 B），out 14 个。

### 6.2 调试证据链（为什么是这些改动）

1. **p0 gather outer 回绕**：p0 `[240,320,7]`→`[240,320,16]` 的 gather outer=H*W=76800>65535；设备 flat 行 0..11263 读到的是 local 行 65536..76799（回绕），行 65536..76799 未写（mismatch 出现在 p0 chunk 输出的 0..17 与 102..119 行）。GC 加 `src_off/dst_off` 后 `add_p0_nodes` 行分带：`nbands=ceil(H*W/60000)`，`bh=ceil(H/nbands)`；320x240 → 2 band×120 行（每 band dims `[38400,7,1]`，`src_off=r0*W*7`，`dst_off=r0*W*16`），64x40 不变。修后 p0nc 5 chunk 与 p0 combine（rows=120, dst_row=2560, dst_off 0/512/1024/1536/2048）均 0 mismatch。
2. **stock gather 的 TMA box 限制**：`gather_geom_probe.py`（`/data/local/tmp/fsr4_npu/xmnpu/fsr402_full/dbg_gather`，单 gather i8 只判 launch）实测：

| outer,D,inner,K | per-slice box = inner*K*1B | 结果 |
|---|---|---|
| 1,120,2560,60 | 153,600（>128KiB） | **FAIL** rc=8 StreamSync=14 |
| 1,120,2560,64 | 163,840 | **FAIL** |
| 1,120,2048,60 | 122,880 | OK |
| 1,120,2560,32 | 81,920 | OK |
| 1,120,2560,1 / 16 | 2,560 / 40,960 | OK |
| 60,160,16,64 | 1,024 | OK |
| 60,160,16,60 | 1,024 | OK |

   - 结论：限制是 **TMA 输出 box 每 slice 的 `W=inner, H=K` 字节数≈`<128KiB`（0x20000）**，与 `outer` 无关（p0_x16 outer=38400 但 `inner*K*2=32B` 正常；outer 维度在 TMA 第三维/循环里）。
   - 320x240 full 第一次设备失败即由此触发：前缀二分 `prefix_test.py` 显示 K=3240 OK、K=3247 FAIL（rc=8, StreamSync=14, 116.510ms）；首个致命 plan node 是索引 3246 的 `n3022_p11_n2 gatherInt8TmaSt`（`dims=[120,160,16], axis=0, K=60, inner=2560, outer=1`）。该节点来自旧 `_skip_slice_src` 的行优先 skip gather（axis=0 全宽行 gather 的 inner=2w*cout=2560，K=2hc=60 → box=153,600B）。
   - 改为列先行后：先列 gather（dims `[2h,2w,cout]`, axis=1, K=2Wc≤64, inner=cout=16 → 输出 `[2h,2Wc,cout]`；box 每 slice=inner*K=1024B，outer=2h=120），再行 gather（dims `[2h,2Wc,cout]`, axis=0, K=2hc=60, inner=2Wc*cout=1024 → box=61,440B）。全 320 full IR 的 gather per-slice box 最大 61,440B（p11 n2/n3/n17/... 的 row gather），其余 ≤30,720/16,384B。
3. **全链 320 单图首跑（copy2d 之后）失败排查**：`test_xmnpu_fsr402_full.py --verify` 在 64x40 全过、320 本地全过，但设备 320 在 `midaGraphInstantiate -> 0 (542.333ms)` 后 `LaunchGraphAsync=0 StreamSync=14 DeviceSync=14 (117.053ms)`、`graph-launch nodes=4441 FAILED rc=8`；用 `prefix_test.py` 前缀二分 + `gather_geom_probe.py` 定位到上述 p11 skip gather，修复后 14/14 全过。
4. **runner 大图 SIGABRT**：kc-elem fast 480x360 plan n=11020 在 `graph roots(15) rc=0:` 后 rc=134；原因 `n*n` 向量 1.94GB；加 `n<=4096` 门控后跳过 edges 诊断，不阻碍 instantiate/launch（kc-elem 真机 --verify 待其复跑）。

### 6.3 当前结论

- 64x40：**完成**（单图设备真 exact，1897 nodes）。
- 320x240：**完成**（单图 chunked 设备真 exact，4133 IR nodes / 4441 plan node 行，14/14 pass dev==host==ref；§5.3）。
- 代价：buffer 总大小 1.28GB（逐 buffer 不复用）、plan 2.54MB、设备执行段 15.8s（instantiate 977ms + launch 344ms + 输出写盘/调度）；后续优化方向见 §8。

## 7. 可部署性（输入来自设备图像/GPU 的路径）

- **当前 plan 不嵌入输入 hex**：`GC.compile_graph` 把所有 `init=hex:` 的输入在 plan 中降级为 `buf NAME SIZE in`（数值由 `--emit-in-files`/`EC.emit_in_files` 写成 `NAME.bin`），运行时由 runner 的 `--in-file`/`--in-list` 在开始前 `write_buf(name,0,data)` 加载。64x40 的 plan 有 **855 个** `in` buffer（`x`、各层权重/偏置/scale/mvec/p3_B/p6_Ba/...；`in_list.txt` 855 行），320x240 有 **1880 个**（`inputs.tar` 65,157,120 B，`in_list` 1880 行）；plan 只有尺寸/节点/依赖。`ir["inputs"]`（64x40=66，320x240=188）是构建函数入参计数，不等于 plan in-file 数。
- **换帧/相机/GPU 输入**：只需替换 `x.bin`（或把外部帧写成 `x` 的文件），`--in-file x:x.bin`（或 in-list 中更新 x 行）即可；**无需重新编译 plan**。注意所有输入 buffer 在 `compile_graph` 里都加了 `+4096` 尾 padding（防越界读，尾 4096B 应为 0），`emit_in_files` 写出的 `.bin` 是 buffer 全长（64x40 `x.bin` = 35,840 + 4,096 = 39,936 B；320x240 x 期望 240*320*7*2 + 4,096 = 1,079,296 B）。外部生成 x 文件时须按此补齐尾零。
- **零拷贝/设备驻留输入**：`xmnpu_kgraph_run` 目前只支持 `--in-file`/`--in-list`（文件→buffer 拷贝）与 `--out-file`/`--out-list`（buffer→文件）；plan `buf` 无"绑定外部 VA"指令，runner 也无 `--bind-va NAME:ADDR` 选项。因此 GPU/相机→NPU 零拷贝需要 runner 小扩展（增加外部 VA 绑定/直接传 fd 或 dmabuf）或由 loader/驱动层直接调用 midaMemoryAlloc/映射并把 VA 注入节点的 args。当前阶段统一采用**文件中介**：GPU 写 `x.bin`（+尾零）→ `--in-file`；NPU 输出 `--out-file p13_n7:out.bin` → GPU/host。性能上这是可接受的第一步，后续可在 runner 增加 `--bind-va` 或提供库 API 去掉文件往复。
- 权重/常量（64x40 共 854 个 in-file，320x240 共 1879 个 in-file + x）生产环境建议一次加载/常驻；当前 `verify_device` 为自包含每次打包 `inputs.tar` push（320x240 tar 65MB，含 1880 个小文件及各自 +4096 tail），并不高效；后续应把权重文件常驻设备并用 `--in-list` 指到设备本地路径（runner 自身读设备文件，不经 adb push），脚本可后续优化。

## 8. 限制与剩余项

1. **320x240 设备单图**：**已完成**（copy2d + subbuf 别名 + gather 偏移/分带 + EC skip 列先行；§5.3/§6）。320x240 单图资源：4133 IR nodes / 4441 plan node 行、plan 2,536,626 B、总 buffer 1277.50 MB、aliases 721；设备实测 total 15.8s。
2. **480x360/640x480/960x544 泛化**：**已完成**（task-28/33；§9/§10）。chunked 构建/verify 已参数化到任意 shape；480x360、640x480、960x544 单图本地 + 真机 14/14 pass 0 mismatch（runner `--split-nodes 3000`；960 为 12 段）。1920x1080 仅离线 compile-only 可行（§10.2），未真机。kc-elem 的 fast 14-pass 480x360 单图是独立实验（其旧失败根因是 runner instantiate 节点数过大，见 §9.5）。
3. **性能**：task-33 后最新实测：64x40 单图 1897 nodes、plan 逻辑 1,094,747 B（arena 后 1,304,957 B）、buffers 48.78→8.28 MB、设备 4.0s（本轮）～1.9s（task-28 单独测试）；320x240 单图 4133 IR nodes/4441 plan node 行、plan 2,536,626→2,995,328 B、1277.50→83.63 MB、设备 10.4–10.7s；480x360 25.2s；640x480 45.6s（§9）；960x544 单图 27369 IR nodes、plan 18.79→22.01MB、8.97GB→512.0MB、本地 interpret 54.1s、真机 runner 88.3s（12 段 instantiate 8.25s + launch 2.25s，其余为输入加载/输出写盘；§10.1）。内存瓶颈已通过 `GC.pack_arena` 生命周期复用解决 83–94%；960 的主要时间已转为 runner 输入加载（约 78s）和分段 instantiate；1080 离线统计 2.06GB arena、185541 plan node、62 段。剩余性能工作：per-node 计时/融合优化、输入常驻设备/减少 63k in-file、body/CT2D 评估 stock convSplitHW 融合或减少节点数、真机 `--iters` 测稳态耗时并分解 push/启动/执行/写盘。
4. **模块版本依赖**：BE/EC/EO 仍在并行修改；本文件结果对应 2026-12-18 当前版本（runner md5 `2397e51c6ce0a74816c788c504407415`）；如模块更新后 buffer 名/nodes 数变化需重跑 `test_xmnpu_fsr402_full.py --verify`。需保持 `exact_phase_f16s8.elf`、`elem_072e8e87.elf`、`phase_<hash>.elf` 与 plan 中引用一致；换 shape 时 ELF 名可能随 config hash 变化，`_push_elfs` 会按 plan 自动解析/生成。320x240 plan 还依赖 `demo_add_f16_copy.elf`/`demo_add_u8_copy.elf`（copy2d）；runner 改动后需重新 build 并 push。
5. SDK 同步：task-22 产物已由 lead 同步；task-28 改动（full.py/test_full.py/EC/GC/runner/notes/results）与 task-33 改动（full.py/test_full.py/notes/960+1080 artifacts）由 kc-conv 同步到 `sdk/xmnpu`（§9.7/§10.3）；真机操作仅限 `/data/local/tmp/fsr4_npu` 与 `/data`，未触碰系统分区（bootloader locked，不 remount/不写 /system /vendor）。

## 9. 全链泛化 480x360/640x480 与 buffer 内存优化（task-28，2026-12-18）

### 9.1 结果总表（真机 exact 全链）

`results.json`（2026-12-18 13:43）与 `test_xmnpu_fsr402_full.py --verify --all`（13:45）：

| shape | IR nodes | inputs | aliases | buf(前) | arena / kept / zero | buf(后) | reuse edges | plan 逻辑→arena | 本地 | 设备 | final bits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64x40 | 1897 | 66 | 0 | 48.78 MB | 1.11 / 7.09 / 0.08 MB | 8.28 MB | +3946 | 1,094,747→1,304,957 B | — | **1.9s**（主日志 11.1s*） | `c2e8670c422a5b89` |
| 320x240 | 4133 | 188 | 721 | 1277.50 MB | 12.43 / 70.59 / 0.61 MB | 83.63 MB | +8314 | 2,536,626→2,995,328 B | 7.54s | **10.6s**（10.7s*） | `df2f33b7d7790e7f` |
| 480x360 | 9553 | 479 | 2774 | 2906.91 MB | 16.41 / 159.79 / 0.74 MB | 176.94 MB | +19473 | 6,108,905→7,189,912 B | 16.46s | **25.2s**（24.3s*） | `6086b5ead78cade0` |
| 640x480 | 15718 | 864 | 5701 | 5195.29 MB | 17.71 / 280.22 / 1.23 MB | 299.16 MB | +32110 | 10,295,389→12,102,429 B | 31.2s | **45.6s**（45.5s*） | `1db8b9e6f479922f` |

- 320x240 行是 `evaluate_local_full('320x240')` / `--verify` 的单图 chunked 结果（320 的 per-pass-static 本地项也在 `results.json` 保留）。
- 设备耗时口径：runner instantiate+launch+sync 的 wall time；不含 push/pull/tar 解包/本地 interpret。星号是 `xmnpu_fsr402_full.py --shape all --verify` 主日志的值（含 flock 等待/上一轮设备状态；64x40 那次等锁 11.1s 而单独测试 1.9s）；表格主值是 `test_xmnpu_fsr402_full.py --verify --all` 每项单独持锁的耗时。
- 内存：`buf(前)` 是 arena 前各逻辑 buffer 之和（含输入 +4096 tail）；`arena/kept/zero` 是 `GC.pack_arena` 后的单一 arena、保留 buffer、只读 zero 去重 buffer 大小；`buf(后)=arena+kept+zero`。降幅：64 -83.0%、320 -93.5%、480 -93.9%、640 -94.2%。
- plan node 行数（copy2d 展开后）：320x240=4441、480x360=10785、640x480=18284（见 §9.4 runner 分段日志）；IR nodes 是 `len(ir["nodes"])`（copy2d 每行只算 1 个 IR node）。
- 各 shape 14/14 pass 本地 `GC.interpret` 与真机均 0 mismatch、`device_vs_host_elems=0`、`all_zero=True`（480/640 每 pass 的 fnv 记录在 `results.json`/`test_verify_all.log`）。640x480 为 task-28 额外完成的 shape（原目标为 480x360）。

### 9.2 泛化改动（参数化 chunk/verify）

- **`EC.load_case(shape_name, seed=None)`**（`tools/xmnpu_fsr402_exact_ct2d.py:596`）：64x40/320x240 走历史 `KX._load_model_and_inputs(SHAPES[shape_name])`；其它 `WxH` 走通用路径（要求 `W%8==0 and H%8==0`）——优先加载 `artifacts/xmnpu/fsr402_scale/ref_<shape>_seed0.npz`（已生成 `ref_480x360_seed0.npz`、`ref_640x480_seed0.npz`、`ref_960x544_seed0.npz`、`ref_1920x1080_seed0.npz`，都是 `fsr4_ref.run_model` 的 exact 金标数组，秒级加载），缺失时现场跑 `R.run_model` 一次。`SHAPES = BE.SHAPES` 仍只含 64x40/320x240（给 legacy per-pass-static 用）。
- **`build_static_pass_ir`**（`tools/xmnpu_fsr402_full.py:793`）：`row_chunked = (shape_name != "64x40")`；body 改为调 `BE.build_cnb_chunked_ir` / `BE.build_fnb_chunked_ir`，CT2D 调 `EC.build_pass_ir(row_chunked=True, chunked_cols=True, max_col=32)`。`evaluate_local` 对非 64x40/320x240 直接委托 `evaluate_local_full`；320x240 保留 per-pass static 作历史回归；64x40 仍 `build_full_ir`。`build_full_ir_chunked` 无 shape 硬编码，按 `x_in.shape` 推所有 chunk。
- **列块计数（p0/p3/p6）**：`column_chunks(H,W,C,OC)`（p0 用 (H,W,7,16)，p3 用 (H/2,W/2,16,32)，p6 用 (H/4,W/4,32,64)）：64x40=1/1/1，320x240=5/3/2，480x360=8/4/2，640x480=10/5/3，960x544=15/8/4，1920x1080=30/15/8。p6 每列块要求 96 输出列对齐：480 最后一块 `[64,120,wc_pad=64]` 有效 56 列（pad 8）；640 三块 `[0,64,64],[64,128,64],[128,160,32]`。
- **p0 gather 行分带**：`add_p0_nodes` 对 `H*W>60000` 以 `nbands=ceil(H*W/60000)`、`bh=ceil(H/nbands)` 分带，每带 gather dims `[gh*W,7,1]`、`src_off=r0*W*7`、`dst_off=r0*W*16`（`gather` 新增 `src_off/dst_off` + subbuf 别名，见 `notes/xmnpu-graph-compiler.md`）。320：2 带×120 行（outer=38400）；480：3 带×120 行（38400）；640：6 带×80 行（51200）；960：9 带（`544*960/60000=8.7`）；1080：35 带。均满足 gather `outer<=65535`，同时每 slice TMA box `<128KiB`。
- **body/CT2D 行分块**：`BE.build_cnb_chunked_ir/fnb_chunked_ir` 与 `EC.build_pass_ir` 本身 shape 无关；`EC._skip_slice_src` 保持列优先 gather（每 slice box ≤122880B，480 p9 最大 skip box=122880、p11=49152；640 p9=110592、p11=40960）。p9/p11/p13 列行块数（计算值）：480 2×2 / 5×3 / 9×6；640 3×2 / 8×4 / 15×8。`EC` 输出用 copy2d 按列/行偏移拼进整 pass buffer；p0/p3/p6 列块同样用 `copy2d`（f16/u8）拼进完整输出。
- **`verify_device`（`tools/xmnpu_fsr402_full.py:1045`）**：非 64x40 一律用 `build_full_ir_chunked`；先 `GC.compile_graph`，再 `GC.pack_arena`（默认）；push plan/ELF/`inputs.tar`/in_list/out_list；`timeout_s=1800`（非 64/320）；runner 额外参数 `--split-nodes 3000 --no-inspect`（仅非 64/320；64/320 单段不拆分、保留 inspection）；捕获真实 `RUNNER_EXIT=\$?`（之前 `$?` 未转义导致恒为 0，已修）；结果写 `results.json` 的 shape key（含 `arena` 统计与 `runner_rc`）。`main --shape` 选项：`64x40/320x240/480x360/640x480/both/all`（`all`=四个 shape；960/1080 暂未加入 CLI）。

### 9.3 buffer 内存优化：`GC.pack_arena`（生命周期复用）

`tools/xmnpu_graph_compiler.py:1358` 新增 `pack_arena(comp, pin_names=(), zero_dedup=True, share_arena=True, strong_edges=True, arena_name="__arena0", zero_name="__zero0", align=4096)`：

- **只改写 `comp["plan"]`**，不改 `comp["bufs"]/["nodes"]/["aliases"]`，所以 `GC.interpret` 仍按逻辑 SSA buffer 解释（本地对拍与 plan 复用解耦）；`comp["arena"]` 记录统计。`compile_graph` 的 `buf` 行变为：保留 buffer 原样；新增 `buf __arena0 SIZE zero`、`buf __zero0 SIZE zero`；把复用/去重 buffer 改为 `subbuf NAME __arena0 OFF SIZE` / `subbuf NAME __zero0 0 SIZE`；原有 subbuf（copy2d/gather 别名）保留；节点/edges 原样 + 追加 reuse edges。runner 已支持 subbuf（task-22），无需改 runner 即可复用内存。
- **引用收集**：解析 plan 的每个 `node` 参数，`ptr/va/tma` 取 `p[1]`，`va5` 取 `p[2]`（`arg=va5:HEX:NAME` 的 NAME 才是 buffer；首版遗漏 va5 导致低估生命周期，已修）；再合并 `comp["nodes"]` 的 `out` 写入集。对每个 base buffer 统计 `first/last` 使用节点与 `users`（节点 id 列表）。
- **分类**：`pin_names`（`pass_outs` 全 14 pass 输出 + `ir["outputs"]`）保留为独立 `buf`；非 pinned 且 `init=out` 的 buffer 是写入型临时量，按 `[first,last]` 区间 best-fit 装入 `__arena0`；非 pinned、`init=zero` 且没有任何节点写入的只读常量（如 dummy B 操作数）去重到 `__zero0`（取最大尺寸，0 偏移）；其它 buffer（如输入/权重 `init=in` 或未引用的 out）保留。`unref_out` 统计未引用 out（当前 960/1080 均为 0）。
- **正确性关键（strong_edges）**：对每个复用槽，旧 owner 到新 owner 的交叠风险来自旧 owner 的所有读者而非仅最后节点。初版只加 `prev_last -> next_first` 一条边，480x360 arena 首次真机在 p04+ 出现 mismatch（p00–p03 0，p04 chunks 除 chunk 3 行 54..71 正确外其余 0.26 正确率、maxabs=255，数值接近 ref——典型读到被提前覆盖的旧 buffer）；改为 `strong_edges=True`（对 `users[prev_name]` 每个节点→`node_recs[f].id` 加 edge，去重）后 480 全 0。`share_arena=False` 或仅 `zero_dedup` 当时也都全 0，证明根因是复用时序边不足。保留 `strong_edges` 开关便于对比；`pack_arena` 末尾对同时 live 的共享 buffer 做区间重叠断言。
- **效果**：表见 §9.1；480 2.91GB→176.9MB、640 5.20GB→299.2MB，plan 仅增约 0.3–1.8MB（+5%～19%，subbuf/edge 文本）；arena 大小约 16–18MB 量级（等于峰值活跃临时量）。`evaluate_local_full`/`verify_device` 均调用 `GC.pack_arena(..., pin_names=set(pass_outs.values()) | set(ir.get("outputs", [])), **(arena_kwargs or {}))`；`verify_device` 收 `arena_kwargs` 可调参。

### 9.4 runner `--split-nodes` 与 instantiate 限制

- **问题**：480x360 chunked 单图（arena 后已降到 177MB）首次真机仍 `SIGSEGV`，日志停在 `instantiate: graph nodes=10785 (1007.499 ms)` 前（fault addr 0x48），rc=139；旧 runner（task-22/md5 `b599…`）对 kc-elem fast 480x360（plan 11020 nodes）同样在 `midaGraphInstantiate` SIGSEGV（见 §9.6）。合成探针：**小 buffer** 下 4096/8192/8193/10785 节点 instantiate 均成功（10785→904ms）；10785 节点+12998 edges 成功（1315ms）；100 节点+8 buffer 总 alloc 2.907GB 成功（7.9ms）——不是单纯内存不足，也不是 `n=10785` 本身必有；是具体图/nodes-边的组合在 ~8k 节点量级触发 instantiate 崩溃（480 arena plan 前缀二分：K=3000/5000/7000/7300/7500/7700/7800/7900 OK，K=7950 OK，K=7990 FAIL；该区 IR 节点 7948–7992 均是 copy2d `DemoAddKernel`，参数上界/count 无异常，根因未完全定位，归因为 midaGraphInstantiate 大型图崩溃/边界）。
- **方案**：`tools/npu/src/xmnpu_kgraph_run.cpp` 增加 `--split-nodes N`（默认 0=整图）：plan 节点序按 N 切段，每段单独 `g_create`→`g_add`（本地 index 映射，跳过跨段依赖，因 plan 按拓扑序且每段 host 同步等待）→`g_inst`→`g_launch`→`stream_sync`→`dev_sync`→销毁；edges 只保留两端都在本段的（跨段顺序由段顺序 + host 同步保证）；`--chain` 可加段内相邻边。另加 `--no-inspect`（跳过 `g_roots/g_node_type` 诊断，日志打印 `graph inspection skipped`）；非 split 模式保留原 inspection，n>4096 时跳过 n² 边枚举（task-22 的 gate 仍有效）。
- **当前 runner**：`tools/npu/src/xmnpu_kgraph_run.cpp` 编译产物 171,072 B，md5 `2397e51c6ce0a74816c788c504407415`（旧 task-22 版 169,520 B / `b599204f909a4f1197b7897cb2e3992c`）。`verify_device` 对非 64/320 加 `--split-nodes 3000 --no-inspect`；64/320 不加（整图单段，真机通过）。
- **480/640 分段实测**：480 plan 10785 nodes / 32471 edges / 20241 bufs（含 subbuf），4 段 `[3000,3000,3000,1785]`，instantiate 约 500/500/277/274ms，launch+sync 约 280/170/200/102ms；640 plan 18284 nodes / 54014 edges / 34401 bufs，7 段 `[6×3000,284]`，instantiate 约 581/582/584/582/547/571/44ms，launch+sync 约 335/211/189/194/222/175/5ms。整图 wall：480 25.2s、640 45.6s（test 口径）。

### 9.5 960x544 / 1920x1080 边界（task-28 时离线估算；task-33 实测/精确统计见 §10）

`artifacts/xmnpu/fsr402_full/arena_scale.json`（离线构建 IR + compile + pack_arena，不含本地 interpret/真机）：

| shape | IR nodes | inputs | aliases | buf(前) | arena / kept / zero | buf(后) | reuse edges | plan 逻辑→arena | build/compile/总 |
|---|---|---|---|---|---|---|---|---|---|
| 960x544 | 27369 | 1804 | 14283 | 8,967,251,616 B（8.97GB） | 31,145,984 / 478,802,720 / 2,088,960 B | **512,037,664 B（0.512GB）** | +56846 | 18,791,483→22,008,887 B | 1.3 / 0.8 / 3.3s |
| 1920x1080 | 128698 | 12019 | 120574 | 37,971,880,720 B（37.97GB） | 84,062,208 / 1,963,741,008 / 8,294,400 B | **2,056,097,616 B（2.06GB）** | +324072 | 99,051,566→116,545,542 B | 5.3 / 4.1 / 24.8s |

- **内存不再是屏障**：arena 后 960 只需 ~0.51GB、1080 ~2.06GB（设备 MemAvailable 约 7–8GB），远小于逻辑 buffer 的 8.97GB/37.97GB；`unref_out=0`。主要代价转为 **plan 文本**（1080 116.5MB、120574 aliases、128698 IR nodes）和 **分段 launch 时间**。
- **真机未验证（估算）**：plan 节点数（copy2d 展开）480/640 比 IR 多约 12–16%；按此估 960 plan ~3.1 万节点 → 3000 分 11 段，1080 plan ~15 万节点 → 约 50 段；按 640 实测 15718 IR/45.6s 线性外推，960 ~80s、1080 ~6min（另加 plan push 116MB/输入 12019 文件 tar、每段 instantiate ~0.5s、launch 时间及设备状态；仅估算，未实测）。`xmnpu_fsr402_full.py` 当前 `verify_device` 非 64/320 的 `timeout_s=1800` 对 1080 可能不够；`--shape` choices 也还没有 960x544/1920x1080（需扩展 CLI/超时后再做真机）；Python `GC.interpret` 对 128k 节点/2.06GB 缓冲的本地对拍内存/时间也尚未测。960/1080 p0/p3/p6 列块=15/8/4、30/15/8，p0 行带=9、35（`ceil(H*W/60000)`），gather/CT2D skip box 约束均满足（几何由同一函数推导）。
- **task-33 注**：以上为 task-28 时估算/旧 CLI 状态，保留作过程记录；960 已真机 14/14 0 mismatch 实测（12 段、runner 88.3s），1080 已用 compile-only 精确统计（62 段、plan 116.5MB、arena 2.056GB）并完成外推；CLI 已支持 `--shape 960x544 --verify` / `--shape 1920x1080 --compile-only`，`--verify` 的 `timeout_s=1800` 对 1080 仍为建议升级为 3600 的项（本次不跑 1080 真机）。详见 §10。

### 9.6 与 kc-elem 协调：fast 480x360 旧失败根因

- kc-elem fast 480x360（`fsr402_fast`，11,020 plan nodes，旧 runner `b599…`）日志止于 `graph edges skipped (n=11020 > 4096; n*n inspection too large)`，随后无 instantiate 行、`device output missing`；原因是 runner 在跳过边检查后仍调用 `midaGraphInstantiate`，该 11k 节点图触发 SIGSEGV（rc=139，与 exact 480 的 10785 节点同界）；不是输入 tar/内存不足（该图 2.91GB buffer，但 arena 后内存远低；`--no-inspect` 单独不解决，需要 `--split-nodes`）。新 runner（`2397e51c…`）支持 `--split-nodes 3000 --no-inspect` 后 exact 480/640 均通过；fast 路线需同样加参数/改其 runner 调用；已在 13:16 左右消息 kc-elem 并抄送 lead。exact 路线与 fast 路线共享 runner 新版本，二者 README/note 中旧 md5 需要更新。

### 9.7 复核命令、产物与剩余限制

- 回归：`tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py --verify --all` → 2026-12-18 13:45 `ALL TESTS PASSED`：11 项（9-shape geometry、480 p6 padding、64/320 per-pass、320_full、480/640 本地 + 64/320/480/640 真机）；日志存 `artifacts/xmnpu/fsr402_full/test_verify_all.log`。主验证：`tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --shape all --verify` → EXIT 0，写 `results.json`（64 11.1s*、320 10.7s*、480 24.3s*、640 45.5s*）；日志 `artifacts/xmnpu/fsr402_full/verify_all.log`。runner 重编：`tools/xmnpu_kgraph_test.py` 的 `build()`（编出 `tools/npu/out/xmnpu_kgraph_run`，171,072 B / `2397e51c6ce0a74816c788c504407415`）。
- 修改文件：`tools/xmnpu_fsr402_full.py`（`build_full_ir_chunked`、`evaluate_local_full`、`verify_device`、`build_static_pass_ir` 行分块判定、main `--shape`）、`tools/xmnpu_fsr402_exact_ct2d.py`（`load_case` 通用 shape/ref npz）、`tools/xmnpu_graph_compiler.py`（`pack_arena` 及 `evaluate_local_full`/`verify_device` 挂钩）、`tools/npu/src/xmnpu_kgraph_run.cpp`（`--split-nodes`/`--no-inspect`/instantiate 日志）、`tools/test_xmnpu_fsr402_full.py`（480/640 本地+真机测试、arena 断言、`--all`）；artifacts：`results.json`、`local_480x360.json`、`local_640x480.json`、`arena_scale.json`、各 shape `device.log`、`test_verify_all.log`、`verify_all.log`；本 note 与 `notes/xmnpu-graph-compiler.md` 已更新；改动同步到 `sdk/xmnpu`（`tools/`、`tools/npu/src`、`src/`、`out/`、`notes/`、`artifacts/xmnpu/fsr402_full/`；保留 lead 其它同步内容）。
- **剩余限制**（task-28 记录；task-33 更新见 §10.3）：1) 960x544/1920x1080 在 task-28 时仅离线构建+arena 估算，未真机、未 `GC.interpret` 全量对拍（task-33 已实测 960 真机并完成 1080 compile-only，见 §10）；CLI/超时/内存/输入 tar 的 task-33 状态见 §10.3；2) `--split-nodes` 只是绕过 instantiate 崩溃的工程手段，分段数（480=4、640=7）带来多次 instantiate+host sync，未做按连通分量合并/减少节点数优化；3) 480/640 设备 timing 受 .devlock 等待、系统负载、plan push/输入解包影响；4) runner `--no-inspect` 关闭了大图诊断，调试时可用小 N split 或减 shape 定位；5) `GC.interpret` 仍按逻辑 buffer 全量分配（本地内存未走 arena），大 shape 本地对拍需要主机内存（1080 逻辑 38GB 可能不可行）；6) 64/320 的设备时间在不同运行间有波动（见 §9.1 星号），回归断言只依赖 mismatch/all_zero/arena 统计，不依赖耗时。

## 10. 960x544 真机验证与 1920x1080 离线可行性（task-33，2026-12-18）

### 10.1 960x544 单图真机结果（14/14 pass 0 mismatch）

`evaluate_local_full('960x544')`（GC.interpret）与 `verify_device('960x544')`（arena + runner `--split-nodes 3000 --no-inspect`，持 `.devlock`）：

| 指标 | 值 |
|---|---|
| IR nodes / inputs / bufs / aliases | 27,369 / 1,804 / 49,858 / 14,283 |
| plan 逻辑 → arena | 18,791,483 → 22,008,887 B |
| plan node 行 / edges / buf 行 / subbuf 行 | 33,945 / 96,995 / 13,221 / 50,922 |
| buffers 逻辑前 → arena 后 | 8,967,251,616 B（8.97GB）→ 512,037,664 B（0.512GB） |
| arena / kept / zero | 31,145,984 B（26,373 subbuf）/ 478,802,720 B（13,219 buf）/ 2,088,960 B（10,266 ro） |
| reuse edges | +56,846 |
| hex in-files / 文件字节 / raw / chars | 12,871 / 420,908,832 / 369,383,200 / 738,766,400 |
| output_bytes / final ref bits | 25,647,104 B / `56eff91651b3122a` |
| 本地 GC.interpret | `all_zero=True`，14/14 pass mismatch=0，**54.12s**，final bits `56eff91651b3122a` |
| 真机 | `all_zero=True`，14/14 pass **device==host==ref 0 mismatch**（maxabs=0、dev_vs_host=0），**seconds=88.3s**，runner_rc=0 |
| 真机分段 | **12 段**：`[3000×11, 945]`；instantiate 合计 **8,254.1ms**（首段 721.6ms、末段 194.1ms）；launch+sync 合计 **2,246.4ms**（首段 430.0ms、末段 16.5ms） |
| 构建/编译/arena | compile-only 3.24s（build 1.27s / compile 0.82s / arena 1.15s） |

- 960x544 14 pass 逐 pass fnv（本地与真机一致）：p00 `7094bce639d09978`、p01 `b4ee9b21b6645e23`、p02 `8431be180bd431cd`、p03 `7f1c871b251f1097`、p04 `88d40d2fed9f2f2c`、p05 `beae6de062871b51`、p06 `b17cad97ac9c3d5e`、p07 `e1e58b76703ef626`、p08 `838b018879fc1f99`、p09 `703b02aea64e68f7`、p10 `d9892753ec404d77`、p11 `92f0de2c7f8316d8`、p12 `4e237f7819e037ab`、p13 `56eff91651b3122a`。
- 设备 `seconds` 口径：verify_device 在 adb shell 启动时开始计时（此时 plan/输入 tar 已 push 并解包，但 runner 内 hex in-file 加载、输出写盘都计入；不含 adb push/解包/本地 interpret/pull）。instantiate 8.25s + launch 2.25s 仅 ~10.5s，其余 ~78s 主要为 runner 读取 12,871 个 in-file/421MB（含 +4096 tail）与输出写盘；这与 task-28 时 480（864 in-file, 24.3s）/640（45.5s）的耗时随输入文件数增长的规律一致。
- 结果文件：`artifacts/xmnpu/fsr402_full/results.json['960x544']`（local + device 合并）；独立记录 `local_960x544.json`、`device_960x544.json`；日志 `local_960x544.log`、`verify_960x544.log`；设备日志 `tmp/960x544/device.log`。
- 测试：`test_local_960x544` 函数已直接运行通过（本地 53.1s；`--all` 也会调用它）；`test_device_960x544` 的断言（14 pass device_vs_host==0、arena 值、plan_bytes=22,008,887、device_segments=12、launch_ms>0）已用上述 `verify_device` 记录核对（完整 `--verify --all` 可全量重跑，预计总耗时 ~2–3min）。

### 10.2 1920x1080 离线 compile-only（未真机、未全量 interpret）

`evaluate_compile_only('1920x1080')`（build_full_ir_chunked + compile_graph + pack_arena，不解释/不分配 38GB 逻辑 buffer）；精确数据写 `artifacts/xmnpu/fsr402_full/offline_stats.json['1920x1080']`：

| 指标 | 960x544（实测参照） | 1920x1080（离线精确） | 1080/960 比 |
|---|---|---|---|
| IR nodes / inputs | 27,369 / 1,804 | **128,698 / 12,019** | 4.70 / 6.66 |
| bufs / aliases | 49,858 / 14,283 | **233,016 / 120,574** | 4.67 / 8.44 |
| buffers 逻辑前 | 8,967,251,616 B | **37,971,880,720 B（37.97GB）** | 4.23 |
| arena / kept / zero | 31.15 / 478.80 / 2.09 MB | **84,062,208 / 1,963,741,008 / 8,294,400 B** | 2.70 / 4.10 / 3.97 |
| buffers arena 后 | 512,037,664 B | **2,056,097,616 B（2.056GB）** | 4.02 |
| reuse edges | 56,846 | **324,072** | 5.70 |
| plan 逻辑 → arena | 18,791,483 → 22,008,887 B | **99,051,566 → 116,545,542 B** | 5.27 / 5.30 |
| plan node 行 / edges | 33,945 / 96,995 | **185,541 / 537,496** | 5.47 / 5.54 |
| buf 行 / subbuf 行 | 13,221 / 50,922 | **64,516 / 289,076** | 4.88 / 5.68 |
| split segments @3000 | 12 | **62**（61×3000 + 2541） | 5.17 |
| hex in-files / 文件字节 / raw / chars | 12,871 / 420.9 / 369.4 / 738.8 MB | **63,102 / 1,722,644,944 / 1,469,264,336 / 2,938,528,672 B** | 4.90 / 4.09 |
| output_bytes | 25,647,104 B | **101,663,744 B** | 3.96 |
| build / compile / arena / 总 | 1.27 / 0.82 / 1.15 / 3.24s | **5.29 / 4.20 / 15.20 / 24.69s** |  — |
| final ref bits | `56eff91651b3122a` | **`d9e5a5d1054db4f9`** | — |

- 1080p 分块数（与 960x544 同一代码计算）：p0/p3/p6 列块 = **30/15/8**；body 行块 p1/p2=108、p4/p5=54、p7/p8=17、p10=54、p12=108；p9=17×8=136、p11=54×15=810、p13=108×30=3240；总 chunk 4759（960 为 650：p0/p3/p6=15/8/4，body 25/25/13/13/5/5/13/25，p9 20、p11 104、p13 375）。p13 实际块数远大于早期“180 块”的粗估，解释了 185,541 plan node 行。
- **编译可行性**：已实测通过（24.7s，主机 62GB RAM；仅 compile-only，无 buffer 数据分配）。**真机可行性（未实测，仅外推）**：arena 2.056GB，低于设备 MemAvailable 8.47GB；设备 /data 178GB 足够容纳 plan 116.5MB + 输入 1.72GB + 输出 102MB；风险主要是 runner 输入加载与传输时间：960 实测 runner 88.3s（12,871 文件/421MB，其中 inst+launch 10.5s）；1080 输入文件 63,102 个（4.9×）、输入字节 4.09×、分段 62（5.17×）→ 按线性/文件数外推 runner 约 **6–8 分钟**（输入加载 ~320–380s + instantiate 62×~0.65s≈40s + launch 62×~0.18s≈11s + 输出写盘），再加 adb push 1.72GB/解包/plan 116MB/pull 102MB 约 1–2 分钟，总 wall 约 **8–10 分钟**。`timeout_s=1800`（30min）理论上够用但若设备存储/主机负载慢则余量不大，建议真机前把 1080 的 `timeout_s` 提到 3600 或改为常驻权重/分段输入；本次按任务要求不跑 1080 真机。`GC.interpret` 全量本地对拍需逻辑 buffer 37.97GB + ref 数组，主机 47GB available 理论勉强可行但 128k 节点/233k buffer 的 Python 解释耗时与内存风险高，本次未跑（离线统计已足够评估）。
- 960/1080 的 p0 行带数：`ceil(H*W/60000)` 为 9 / 35；gather outer≤65535、EC skip TMA box≤122880B 均满足；p0/p3/p6 列块数随 shape 参数化。

### 10.3 task-33 代码改动、测试与产物

- `tools/xmnpu_fsr402_full.py`：新增 `OFFLINE_STATS_PATH`、`evaluate_compile_only(shape_name, seed=0, verbose=True, split_nodes=3000)`（返回 mode="compile-only" 的 IR/plan/buffer/hex/kept/output/arena/耗时统计，不运行解释器）、`_write_offline(rec)`；`verify_device` 新增符合 `midaGraphInstantiate -> 0 ... (N ms)` 与 `LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (N ms)` 的 `device_segments`/`device_instantiate_ms`/`device_launch_ms`；CLI 增加 `--compile-only`，`--shape` choices 增加 `960x544`/`1920x1080`，`all` 汇总 64/320/480/640/960；非 compile-only 传入 1920x1080 会报错退出；docstring/usage 更新。
- `tools/test_xmnpu_fsr402_full.py`：geometry 扩为 15 shapes（含 960/1080）；新增 `test_compile_only_64x40`、`test_local_960x544`、`test_offline_1080p_stats`、`test_device_960x544`；`--all/--verify` 追加本地 960，`--verify` 追加真机 960，`--offline` 追加 1080 compile-only；默认追加 compile-only 64。断言值见测试文件（960 本地 27369/1804/plan 18,791,483→22,008,887/arena 31,145,984/kept 478,802,720/zero 2,088,960/after 512,037,664/edges 56,846/final bits；1080 offline 128698/12019/plan 99,051,566→116,545,542/plan_nodes 185,541/edges 537,496/segs 62/hex 63,102/1,722,644,944；64 compile-only 1961/66/plan 1,136,742→1,350,186/hex 871/7,001,088）。
- **本轮复核命令与结果**（日志均在 `artifacts/xmnpu/fsr402_full/`）：
  - `tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py` → **ALL TESTS PASSED**（15 shapes、p6 480x360、local 64 bits `c2e8670c422a5b89`、local 320 bits `df2f33b7d7790e7f`、local 320_full nodes 4133/plan 2,536,626/arena 83.6MB、compile-only 64 OK）；日志 `test_default_t33.log`。
  - `test_local_960x544` → OK（53.1s）；`test_offline_1080p_stats` → OK（27.6s）；日志 `test_960_offline.log`。
  - `tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --shape 64x40 --verify` → EXIT 0，14/14 pass device==host==ref 14/14 0 mismatch，`all_zero=True`，设备 `seconds=4.0s`、1 段、instantiate 223.0ms、launch+sync 38.7ms、plan 1,304,957B；日志 `verify_64x40_t33.log`，`results.json['64x40']` 已更新 device 字段。
  - 本地回归 480/640（chunked full）：480 `all_zero=True` final bits `6086b5ead78cade0` nodes 9553 plan 6,108,905 arena 176,939,024 17.6s；640 `all_zero=True` final bits `1db8b9e6f479922f` nodes 15718 plan 10,295,389 arena 299,158,752 30.4s；日志 `local_480_640_regress.log`。
  - `evaluate_local_full('960x544')` → `all_zero=True`，14/14 pass 0 mismatch，final bits `56eff91651b3122a`，54.12s；`verify_device('960x544')` → 14/14 device==host==ref 0 mismatch，all_zero=True，seconds=88.3s、runner_rc=0、12 段、inst 8,254.1ms、launch 2,246.4ms；日志 `local_960x544.log`、`verify_960x544.log`，`local_960x544.json`、`device_960x544.json`，`results.json['960x544']` 已合并 local+device。
  - `--compile-only --shape 960x544`/`1920x1080`/`64x40` → 写 `offline_stats.json`；日志 `compile_only_960x544.log`、`compile_only_1080p.log`（1080: nodes=128698 inputs=12019 plan=99051566B arena_plan=116545542B plan_nodes=185541 segs=62 hex_files=63102 hex=1722.6MB(raw 1469.3MB) kept=1963.7MB total=2056.1MB 24.7s；960: nodes=27369 inputs=1804 plan=18791483B arena_plan=22008887B plan_nodes=33945 segs=12 hex_files=12871 hex=420.9MB(raw 369.4MB) kept=478.8MB total=512.0MB 3.2s）。
  - 回归说明：默认本地测试覆盖 64/320/320_full 与 480 p6 padding；480/640 本地再次通过；真机本轮实测 64（单图，1 段）与 960（chunked，12 段）；320/480/640 真机结果沿用 task-28 的 `test_verify_all.log`/`verify_all.log` 与 `results.json`（本轮只改 CLI/统计/文档，未改图构建/kernel/runner），若需全量重跑：`tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py --verify --all`（新增 960 真机，预计总耗时增加 ~1.5–3min；runner 仍需 md5 `2397e51c6ce0a74816c788c504407415`）。本轮 runner 未修改。
- **同步 sdk**：本次 task-33 改动文件同步到 `sdk/xmnpu` 对应路径（仅复制本条改动并 cmp 校验，保留 sdk 中其他 agent 最新内容）：`tools/xmnpu_fsr402_full.py`、`tools/test_xmnpu_fsr402_full.py`、`notes/xmnpu-fsr402-full-chain.md`、`artifacts/xmnpu/fsr402_full/{results.json,offline_stats.json,local_960x544.json,device_960x544.json,local_960x544.log,verify_960x544.log,verify_64x40_t33.log,compile_only_960x544.log,compile_only_1080p.log,test_default_t33.log,local_480_640_regress.log,test_960_offline.log}`。
- **剩余限制/后续**：1) 1920x1080 仅 compile-only，未真机、未全量 GC.interpret；runner 输入加载占 ~78s/960，1080 按输入文件数外推 ~6–8min 且 timeout 1800s 余量建议提高到 3600 或做权重常驻/减少 in-file；2) 960 真机总耗时 88.3s 中 inst+launch 仅 10.5s，最大单项为输入加载；后续可做设备常驻权重、合并小 in-file、减少 plan/sub-buf 行；3) `--split-nodes 3000` 的段边界/按连通分量合并未优化；4) 本地 `GC.interpret` 1080 内存风险高；5) 设备耗时受 `.devlock`/系统负载影响，回归断言只依赖 mismatch/all_zero/arena。

## 11. 1920x1080 行分块同名碰撞根因修复与 task-94 设备/离线验证（2026-12-22，kc-p3）

### 11.1 真机首跑（pack_in_buffers，62 段）与 +4096 严格校验

- 2026-12-22 13:01 在 lead 批准的窗口执行 `tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p --pack-in-buffers`
  （报告 `models/reports/p3_fsr4_1080p_device_2.{json,md}`，证据 `models/reports/evidence/p3_fsr4_1080p_20261222_130113/`）：
  preflight ok（Uid 0、MemAvailable 8.72GB、boot_id 记录）、plan 117,788,392B（sha `acd5a830…`）、`pack_in`: 55 pools /
  63,102 in 打包、auto_split 62 段（`--split-nodes 3000 --no-inspect`）、runner **RUNNER_EXIT=0**、launch 62/62、
  device log 无错误、141.0s、post_check ok（boot_id 不变、内存正常）。
- 失败点仅在于输出**大小**：runner 按 `buf` 声明大小写出（每个输出 = 期望 + 4096B 零尾），而 strict 比较器误要求
  `len == ref.nbytes`，导致 14 个输出全部判 size mismatch、abort；`p0_out..p13_out` 尾部 4096B 全 0（既有约定：
  xmnpu_fsr402_full 所有输入/权重/输出 buffer +4096 tail，见 §2/§9。**不是 pack_in 的问题**）。
- 离线独立逐位（按 `raw[:ref.nbytes]` 对 `xmnpu_fsr402_scale/ref_1920x1080_seed0.npz`）：
  pass0 **0 mismatch**（逐位一致）；pass1 65,054/8,294,400（rows 510–514）；pass2 88,032（509–515）；
  p3 49,824（254–257）；p4 60,424（253–258）；p5 74,052（252–259）；p6 37,659（126–129）；p7 56,710（125–130）；
  p8 73,060（124–131）；p9 158,408（246–265）；p10 202,828（245–266）；p11 347,916（488–535）；p12 440,893（487–536）；
  p13 1,702,592/16,588,800 f16（max|Δ|=21.84，rows 10–19 与 972–1075）。→ **除 +4096 之外还有真实逐位失配**，
  且呈局部行带而非随机。

### 11.2 根因：row-chunk 展开时节点/out 名碰撞（960x544 也有 4 组）

- 1080p IR 共 128,698 节点，其中 147 个 out 名重复被不同 op 写（`dupir` / `dupir2` 诊断）：如 `p04_n_p04c1167`
  由 `p04c11` chunk 的 counter 67 与 `p04c116` chunk 的 counter 7 同时产生；`p01_n_p01c1053` 同时是
  `dense_f16_f32`（703）与 `dense_s8_f32`（2743）的 out；`p01_q_p01c5105` 同时是 `stock_quant` 两次；`p01_out`
  又多次被 copy2d 写（copy2d 本来就是合法多写）。plan 中同名 out 的后写/解析冲突破坏了行块依赖（pass1 的
  rows 510–514 对应 r0=510 块的 `c510` 名碰撞；p13 的 972–1075 对应 x1024 列块/行块同名）。
- 960x544 IR（27,369 节点）同样有 4 组非 copy2d/gather 碰撞：`p04_n_p04c1167`、`p05_n_p05c1167`、
  `p10_n_p10c1167`、`p11_n_p11c1167`（`pXXc11` + counter 67 vs `pXXc116` + counter 7）；此前 960 真机通过只是
  分段执行顺序的侥幸（同 chunk 的 copy 在同一 segment、写覆盖未暴露），属于同一真实 bug。已按 lead 裁决统一修
  全部碰撞，不保留 legacy 开关或旧 sha。
- 唯一允许的多写：`copy2d`（分段别名写 output 不同偏移）、`gather`（disjoint band 写同 buffer），由静态检查
  `BE.validate_unique_ir_names(ir, allow_multi_out=("copy2d","gather"))` 精确放行。

### 11.3 修复与静态检查

- `tools/xmnpu_fsr402_body_e2e.py`：
  - `GraphBuilder(tag, used_names=None, unique_suffix=None)`：`_used` 跨 chunk 共享注册表；`new_name` 仅在冲突时追加
    `unique_suffix`（chunked builder 传 `_r{r0}`），继续冲突再 `_r{r0}_{n}`；`_generated` 放行内部 `new_name` 刚生成
    的名字（避免 const_f32/node 的假重复报错）；`add_input_bytes`/`node` 显式名与 input 名重复时 `ValueError`。
  - `build_cnb_chunk_ir`/`build_fnb_chunk_ir` 接受 `used_names`；`*_chunked_ir` 每 chunk 传 `used_names=used`，
    合并后 `validate_unique_ir_names`。
  - `validate_unique_ir_names(ir, allow_multi_out=(), what="IR")`：重复 input 名、node out 等于 input 名、重复 out
    非 allow 组合均报错（消息含两 producer node 索引/op）。
- `tools/xmnpu_fsr402_full.py`：`build_full_ir`/`build_full_ir_chunked` 末尾校验（允许 copy2d/gather）；
  `tools/xmnpu_fsr402_exact_ct2d.py::build_pass_ir` 末尾校验（CT2D pass 可能含 copy2d/gather）。
- 影响面无碰撞的 shape（64x40/320x240/480x360/640x480）：plan sha 全部不变（见 §11.4/测试）。
- **+4096 严格校验修复**：`tools/xmnpu_fsr402_full.py` 新增 `OUTPUT_TAIL_SLACK=4096` 与
  `compare_strict_output(dev_raw, ref, declared_bytes, slack=4096)`：要求 `len(dev_raw)==declared`（= `comp["bufs"][out]["size"]`）、
  `declared ∈ {ref.nbytes, ref.nbytes+slack}`、tail 必须全 0，再以 `dev_raw[:ref.nbytes]` 逐位比；`verify_device` strict
  分支改用该函数（非 strict 仍按 ref.nbytes 截断）。

### 11.4 本地验证（无设备）

- 单元测试 `tools/test_xmnpu_fsr402_chunks.py`：**5/5 → 6/6**（`--full` 加 `test_1080_single_pass_golden`，103.58s）：
  `test_validate_unique_ir_names`、`test_graph_builder_shared_registry_suffix`、`test_uncollided_plan_shas_unchanged`
  （64x40/320x240 新 sha 不变）、`test_960_ir_no_bad_duplicates_and_suffixes`（1080/960 非 copy2d/gather 重复=0；960 唯一
  带后缀名 4 个：`p04/p05/p10/p11_n_pXXc1167_r116`）、`test_compare_strict_output`（+4096/0/任意 slack 拒绝/非零 tail
  拒绝/size mismatch 拒绝）、`test_1080_single_pass_golden`（p1 34.8s、p12 31.2s、p13 36.9s）。
- 1080p 单 pass 本地 interpret 对 fsr4_ref golden：p1 **0/8,294,400**（540 行全过，fnv `e8e425d33c349864`）、
  p12 **0/8,294,400**（fnv `0a84cced6eac4c13`）、p13 **0/16,588,800**（fnv `ad0c7e93c2120c73`）。
- 960x544 新 plan 全图 local interpret：`all_zero=True`，**14/14 pass 0 mismatch**，final bits
  `56eff91651b3122a`（与旧 golden 一致），58.6s。
- 960x544 新 plan：IR nodes 27,369 / inputs 1,804 / 108 chunksized body 等；unpacked plan `7918597084612c9183006a28e1561826a34ed21124dd582a75c0482970da1b29`
  （22,010,377B，已写入 `artifacts/xmnpu/fsr402_full/tmp/960x544/plan.xkg`，旧 `d41926e9…` 22,008,887B）；
  packed（pack_in）`1952a35bec95834b67c5e926e50bc2d2d923226018c3c3b895a5a0eb6a5fe3df`（22,262,534B；14 pools，in 12,871，
  pool_total 442,671,104B，plan top buf 13,221→364，subbuf 50,930→63,801，seg 12 段 `--split-nodes 3000 --no-inspect`，
  guard ok / preflight ok）。
- 1080p 新 plan（`build_full_ir_chunked → compile_graph → pack_arena → pack_in_buffers`，106.6s）：
  unpacked `d446249a0f81e809f08cd78baaedee05b78c76c353c0f96a99eb7d4aa9ba8a1b` 117,161,980B；
  packed **`c1d510984daac1e20a62c23a33e9578089d7a7d8bb0d30e075cd97d0e36363bc`** 118,404,990B（已写入
  `artifacts/xmnpu/fsr402_full/tmp/1920x1080/plan.xkg`，旧 `acd5a830…` 117,788,392B）；auto-split **62 段**
  （61×3000 + 2541，`--split-nodes 3000 --no-inspect`）；`guard.validate_plan(strict=True, waiver=True)` ok（1 warning
  PLAN_LARGE_INSTANTIATE）；preflight ok（errors=0 warnings=1 missing=0）；pack_in：63,110 in → 55 pools（总 1,841,414,144B），
  top buf 64,524→1,469、subbuf 289,276→352,386、plan +1,242,850B（+1.06%），slack 118,736,432B（internal 118,688,944 + tail 47,488）。
  统计归档：`artifacts/xmnpu/fsr402_full/p3_1080p_namedfix_stats.json`、`p3_960x544_namedfix_stats.json`。
- 回归（2026-12-22 14:06–14:09）：`tools/test_xmnpu_fsr402_full.py` 默认 **ALL TESTS PASSED**（local 64x40 bits
  `c2e8670c422a5b89`、local 320x240 bits `df2f33b7d7790e7f`、320_full nodes 4133/plan 2,536,626B/arena 83.6MB、
  compile-only 64 plan 1,350,186B）、`tools/test_xmnpu_memplan.py` **23/23**（38.08s）、
  `tools/test_xmnpu_p3_compare.py` **14/14**（20.25s）、`tools/test_xmnpu_fsr402_ct2d.py --local-only --shape both`
  通过；`test_xmnpu_fsr402_body.py --selftest` / `test_xmnpu_fsr402_exact_ct2d.py --local-only` 见运行日志。

### 11.5 新 plan 真机复测：960x544 与 1920x1080 均 PASS（2026-12-22 14:13–14:22，lead 批准窗口）

- **阶段 1 — 960x544 新 plan**（`tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --verify --shape 960x544`）：
  preflight/local/device 顺序执行；run 前本地 interpret 14/14 pass 0 mismatch（final bits `56eff91651b3122a`，54.9s）；
  真机 plan 22,010,377B sha `7918597084612c9183006a28e1561826a34ed21124dd582a75c0482970da1b29`（新 unpacked）、
  **12 段**（`--split-nodes 3000 --no-inspect`）、runner_rc=0、`RUNNER_EXIT=0`、instantiate 8,501.9ms、launch 2,371.1ms、
  device 88.9s、**14/14 pass device==host==ref 0 mismatch**（每 pass element_mismatch=0、bytes=0、maxabs=0、dev_vs_host=0）、
  all_zero=True；结果写入 `artifacts/xmnpu/fsr402_full/results.json['960x544']`（device 字段）与
  `artifacts/xmnpu/fsr402_full/tmp/960x544/device.log`（约 16MB）。
- **阶段 2 — 1920x1080 新 packed plan**（`tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p --pack-in-buffers`）：
  preflight ok（adb device、root uid=0、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime 383,187.84s、
  MemAvailable 8,967,992kB、/data free 182,137,200kB、`.devlock` 存在、无其他 runner、host runner ok）；
  plan 118,404,990B sha **`c1d510984daac1e20a62c23a33e9578089d7a7d8bb0d30e075cd97d0e36363bc`**；pack_in applied：
  63,110/63,110 in → 55 pools、pool_total 1,841,414,144B、top_bufs 64,524→1,469、subbufs 289,276→352,386、verify=True；
  auto-split **62 段**（61×3000+2541，`--split-nodes 3000 --no-inspect`，timeout_s=3600，`host_compare=False`）；
  runner_rc=0、runner_exit=0、`RUNNER_EXIT=0`、launch_count=62、device_segments=62、
  instantiate 25,082.5ms、launch 10,991.1ms、**device 167.9s**（runner 输入加载+尾部写盘占主）；
  **14/14 输出逐位 0 mismatch**（element_mismatch=0、bytes_mismatch=0、maxabs=0、fnv64==ref_fnv64；e.g. p0
  `b63f672068a893a4`，p13 `d9e5a5d1054db4f9`）；14 个输出 `got_bytes==declared_bytes`、`declared==ref+4096`、
  `tail_bytes=4096`、**tail_zero=True**、size_ok=True（strict 比较器全通过）；all_zero=True；
  post_check ok：boot_id 不变、uptime 383,512.17s（+324s，与 325s 执行一致）、MemAvailable 9,153,592kB、root=uid=0；
  **status=pass、ok=True、abort_reason=None**。
- 报告/证据（不覆盖旧失败报告，新文件名）：`models/reports/p3_fsr4_1080p_device_3.json`、
  `models/reports/p3_fsr4_1080p_device_3.md`；证据目录
  `models/reports/evidence/p3_fsr4_1080p_20261222_141654/`（device.log 71.7MB、in_list.txt 2.5MB、out_list.txt、
  report.json/md、sha256sums.txt；elf 13 个、out sha 14 个）。旧失败报告 `p3_fsr4_1080p_device_2.*` 保留。
- `notes/xmnpu-p3-memory.md` §3.6 已同步；`sdk/xmnpu` 同步待 lead/P4 统一处理。1080p 全图本地 interpret 仍未跑
  （38GB 逻辑 buffer / 128k 节点；已有 960 full + 1080 单 pass + 真机 14/14 逐位证据）。
