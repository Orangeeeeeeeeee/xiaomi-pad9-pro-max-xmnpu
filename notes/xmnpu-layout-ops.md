# xmnpu NHWC 布局原语（task-41 P1-LAYOUT，kc-elem）

> 状态：**完成**（本地 30/30 + 真机 30/30 PASS；preflight PASS；无新 ELF）。
> 日期：2026-12-21。
> 相关文件：
> - `tools/xmnpu_layout_ops.py`（新；高层 layout 节点 + lowering helper API + `expand_ir`）
> - `tools/test_xmnpu_layout_ops.py`（新；独立 numpy byte-exact 参考 + 本地/真机测试）
> - `tools/xmnpu_graph_compiler.py`（仅 3 行 hunk：line46 import LO、line477 compile_graph 首行 `ir = LO.expand_ir(ir)`、line1001 interpret 首行 `ir = LO.expand_ir(ir)`；当前 md5 `d2ee7ee032025851cc84b36139615a84`，1646 行；kc-asm 的 PL 三行并行位于 47/478/1002）
> - `notes/xmnpu-layout-ops.md`（本文件）

## 1. 目标与总体方案

P1 模型（squeezenet11 / mobilenetv2 / resnet18_v2 / super_res / mnist）需要 NHWC 物理布局上的
通道补零/切片/拼接/拆分、NHWC↔NCHW 转置、pixel shuffle（super_res 的 reshape+transpose 模式）、
H/W 零填充与通用 permute。根据 kc-ir 对齐结论：**内部物理张量统一 NHWC（f16 连续），逻辑
C 与物理 C 分离（物理 C = ceil16(OC)）**；ONNX 边界的 NCHW 逻辑输入/输出由 kc-ir 在 plan IR 外
（host）处理，图内核侧只需要 NHWC 通道 pad/slice 等原语。

设计约束：
- **不新增 ELF/内核**：所有原语展开为图编译器已有的两个原语节点：
  - `copy2d`（tile `demo_add_<f16|f32|u8>_copy.elf`，`DemoAddKernel`，2D 跨步字节搬运）；
  - `gather`（`elf30_gatherFloat.elf`，`gather{Int8,Uint8,Half,Float}TmaSt`，`[outer,D,inner]→[outer,K,inner]`）。
- 高层 `layout_*` 节点由 `expand_ir(ir)` 在 `compile_graph` 与 `interpret` 入口展开；`interpret`
  因此验证的是**展开后的原语语义**，测试再与独立的 numpy 字节级参考对拍，真机与 `interpret` 逐字节比对。
- dtype 支持 `f16 | f32 | u8 | i8`；i8/u8 搬运走 `u8`（1B）copy2d/gather。

## 2. 高层节点字段（IR）

所有节点含 `op`、`in=[src]`（concat 为多 src）、`out`（split 为 `outs`）、`dtype`（默认 f16）以及几何字段。
尺寸一律为**元素单位**（非字节）；`src_c`/`dst_c` 是 NHWC 行物理 stride（常为 16 对齐的物理通道数，
逻辑通道数 `c_in` 可小于它，未用通道不读取/置 0）。

| op | 字段 | 语义 |
|---|---|---|
| `layout_channel_pad` | `n,h,w,c_in,c_pad[,src_c]` | 每行复制前 `c_in` 通道（源行 stride `src_c`，默认 `c_in`）到 dst 行 stride `c_pad`（`c_pad>=c_in`）；`dst[c_in:c_pad]=0` |
| `layout_channel_slice` | `n,h,w,c_in,c_out[,ch_off=0]` | `c_in`=源行物理 stride；复制 `[ch_off, ch_off+c_out)` 到 packed dst（行 stride `c_out`）；支持非 16 对齐 |
| `layout_channel_concat` | `n,h,w,cs,src_cs[,dst_c][,dst_offsets]` | `in=[s0,s1,...]`；每源复制 `cs[i]` 通道（源行 stride `src_cs[i]`）到 dst 偏移 `dst_offsets[i]`（默认累积 cs）；`dst_c` 默认 `max(off+cs)`；未写通道=0 |
| `layout_channel_split` | `in=[src],outs=[...],n,h,w,c_in,parts[,ch_offsets]` | 展开为每 part 一个 slice 节点 |
| `layout_transpose_nhwc_nchw` | `n,h,w,c[,src_c]` | `[n,h,w,src_c]→[n,c,h,w]`（取前 `c` 通道） |
| `layout_transpose_nchw_nhwc` | `n,c,h,w[,dst_c]` | `[n,c,h,w]→[n,h,w,dst_c]`（`dst_c` 默认 `c`；pad 通道=0） |
| `layout_pixel_shuffle_nhwc` | `n,h,w,c_out,r[,src_c]` | 源 `[n,h,w,src_c]`（`src_c>=c_out*r*r`，默认 `c_out*r*r`）→ packed `[n,h*r,w*r,c_out]`；源通道 `oc*r²+dy*r+dx → 目标[h*r+dy, w*r+dx, oc]`（等价 ONNX `Reshape[-1,1,r,r,H,W]→Transpose[0,1,4,2,5,3]→Reshape[-1,1,H*r,W*r]`，super_res 中 `r=3, c_out=1, c_in=9`） |
| `layout_zero_pad_hw` | `n,h,w,c,pt,pb,pl,pr[,src_c]` | NHWC H/W 零填充 → `[n,h+pt+pb,w+pl+pr,c]`；`src_c==c` 走按行路径，否则逐像素行复制 |
| `layout_zero_pad` | `n,h,w,c_in,c_out,pt,pb,pl,pr[,src_c]` | H/W 零填充 + 通道 pad 合并（dst `[n,H,W,c_out]`） |
| `layout_transpose` | `dims,perm` | 通用小规模 row-major permute（相邻 swap 分解为 copy2d，节点数上限 4096，超限给诊断；NHWC↔NCHW 用专用节点） |

缓冲初始化约定（**重要**）：
- 由 copy2d 写出的 buffer 默认 init `"zero"`（未写区域为 0）——用于 pad/concat/zero_pad 的零填充。
- 由 gather 写出的 buffer 默认 init `"out"`（设备上 0x55 填充）——因此**不要把 gather 与依赖零填充的
  copy2d 混写到同一个输出 buffer**（`add_buf` 合并 init 时 `"out"` 会覆盖 `"zero"`）。需要「gather 结果 +
  零填充」时先用独立 buffer 再 slice/concat 转接。
- 每个 copy2d 节点都带 `out_bytes` = 逻辑输出 buffer 的完整字节数，确保输出 buffer 不会因最后一行
  只写部分通道而小于逻辑张量大小（例如 concat 的最后一源只写 7/32 通道时）。

## 3. 展开规则（`expand_ir`）

- `layout_channel_pad` → 单个 copy2d：`rows=n*h*w`（>60000 分带），`copy=c_in`，`src_row=src_c`，
  `dst_row=c_pad`，`src_off`/`dst_off` 按行带偏移。
- `layout_channel_slice` → copy2d：`rows=n*h*w`（分带），`copy=c_out`，`src_row=c_in`，`dst_row=c_out`，
  `src_off=ch_off`。
- `layout_channel_concat` → 每源一组 copy2d（`dst_off=dst_offsets[i]`，`dst_row=dst_c`）。
- `layout_channel_split` → 每 part 一个 slice。
- `layout_transpose_nhwc_nchw` → 每 `(n,c)` 一个 copy2d：`rows=h*w`（>60000 分带），`copy=1`，
  `src_row=src_c`，`dst_row=1`，`src_off=(nn*hw+p0)*src_c+ci`，`dst_off=(nn*c+ci)*hw+p0`。
  节点数 `n*c*bands`。备选 gather 会受 outer/K 限制且 idx 更多，选 copy2d 更简。
- `layout_transpose_nchw_nhwc` → 每 `(n,c)` 一个 copy2d：`rows=h*w`（分带），`copy=1`，`src_row=1`，
  `dst_row=dst_c`，`src_off=(nn*c+ci)*hw+p0`，`dst_off=(nn*hw+p0)*dst_c+ci`。
- `layout_pixel_shuffle_nhwc`：
  - `r==1`：退化为 copy2d。
  - **fast 路径**（`r*c_out <= 32`）：对每个 `(n,h,dy)` 一个 gather（`outer=w` 分带，`D=src_c`，`inner=1`，
    `K=r*c_out`），索引 `k=pixel*c_out+oc → idx[k]=oc*r²+dy*r+dx`（`dx=k//c_out`），该 gather 直接生成
    目标第 `h*r+dy` 行的 `w*K = w*r*c_out` 个元素；`dst_off=((nn*h*r+hh*r+dy)*(w*r)+x0*r)*c_out`。
    idx 相同（同 dy 跨 n/h）时共享同一显式 idx 输入 buffer。
  - **fallback 路径**（`r*c_out > 32`，或需要分块）：每 `(n,h,dy,dx)`，按 `oc0` 以 `chunk=min(32,c_out)`
    分块 gather 平面 `[w, chunk]` 到临时 buffer，再 copy2d `rows=w, copy=chunk, src_row=chunk,
    dst_row=r*c_out, dst_off=row_dst+dx*c_out+oc0` 写入目标行的交错列。
- `layout_zero_pad_hw` / `layout_zero_pad`：
  - Path A（`src_c==c_in==c_out` 且 `w*c_in <= 65535`）：按目标行带 copy2d `rows=h 段, copy=w*c_in,
    src_row=w*c_in, dst_row=W*c_out`，`dst_off` 每 n 段加 `H*W*c_out`。
  - Path B（`src_c!=c_in`，或合并通道 pad）：逐源行/行带 copy2d `rows=w 段, copy=c_in, src_row=src_c,
    dst_row=c_out`，目标起始 `((nn*H+pt+yy)*W+pl)*c_out`。
- `layout_transpose`：perm 分解为相邻 swap 序列；每步 `(o,a,b,i,I)`（`A=dims[a]`, `B=dims[b]`, `I=内积`）：
  - opt1（交换 a 与 b 采用新 stride）：`O*A` 个 copy2d，`rows=B`（分带），`copy=I`，`src_row=I`，
    `dst_row=A*I`；
  - opt2：`O*B` 个 copy2d，`rows=A`（分带），`copy=I`，`src_row=B*I`，`dst_row=I`；
  - 取 `O*min(A,B)` 较小者；要求 `I <= 65535`（`I==0` 仅当 dims 含 0，不合法）。中间 buffer 名
    `<out>__t<k>`；总节点数超 4096 报 SystemExit 诊断建议改用专用节点/拆分。

`expand_ir` 会为每个不同的 gather 索引向量创建显式 hex 输入 buffer：名字 `__lo_idx_<md5(raw)[:12]>`
（冲突时加 `_<k>` 后缀），在 `ir["inputs"]` 追加 `{"name","bytes","init":"hex:..."}`，gather 节点写
`in=[data, idx_name]` 而非 `idx_hex`。原因：GC gather 编译对 `idx_hex` 固定使用 `<out>__idx` 作为 idx
buffer 名，多个不同索引的 gather 写同一 out 会共用第一个 idx buffer；显式输入名则天然唯一且可去重
（如 pixel shuffle 中同 dy 的全部行共享一个 idx）。展开后 `expand_ir` 幂等：无 `layout_*` 节点时原样返回。

## 4. 限制与约束（实测/已编码检查）

- copy2d TMA 维度是 u16：`rows/src_row/dst_row <= 65535`；`rows` 自动按 `<= 60000` 分带；
  `copy` 宽度可任意，GC 自动按 512 元素分段（每段一个 subbuf 别名节点）。
  **2026-12-23 补充（实测）**：TMA 的 box 宽度不能超过 `p1/p2` 张量宽；对数账上每段
  `seg_max=min(512, copy)` 必须满足 `src_row >= seg_max` 且 `dst_row >= seg_max`。否则
  每行只搬运 `min(seg_max, src_row/dst_row)` 字节——`src_row=1, copy=678` 并非行广播，
  每行只写 1 字节（int8 xpad 曾因此错）。graph compiler 现对 `src_row/dst_row < seg_max`
  的 copy2d 直接 `SystemExit` 拒绝；需要“行广播填充”的 lowering 必须改为物化等宽 strip
  常量（如 `_make_xpad_recipe`）或逐元素写，不得借 copy2d 零宽/小 stride 表达。
- gather：`outer <= 60000`（超过自动分带）；`K <= 32`（保守上限；LC 已有测试覆盖到 K=16，K=32 在
  pixel shuffle r=2 C=16 真机 PASS；K=64/128 走 fallback 分块）；`D` 为 u32 参数不是 TMA 维；
  `inner` 目前仅用 1。
- 两个原语的 buffer 大小规则（不新增字段的现状）：copy2d 用 `need_dst`/`need_src`（可被 `out_bytes`/
  `src_bytes` 覆盖），gather 为 `need+4096`。`out_bytes` 由展开节点携带。
- 输入 buffer 若由用户 inputs 声明（hex 或 `bytes+4096`），大小满足；若布局节点输出作为下游节点
  输入，因 `out_bytes` 完整覆盖逻辑范围，GC 不会因 buffer 偏小而出错。
- 通用 transpose 节点数 `O * min(A,B) * I_nodes`，上限 4096；大张量 4D 重排请用专用 NHWC/NCHW 或
  pixel shuffle 节点。
- 所有 op 的 `validate_node` 在 `expand_ir` 与 helper `_append` 都会调用，非法参数抛 `SystemExit`
  带节点名/字段诊断（供前端/图编译器冒泡）。
- 不含 1B store 路径（仅 1B copy2d/gather 与 f16/f32 copy2d/gather），不触发 dense store 的 1B 坑。

## 5. lowering helper API（kc-ir 使用，已对齐）

`ctx` 只需 `.nodes` 列表（duck-typed）。每个 helper 校验并 append 一个高层节点 dict，返回目标 buffer 名
（`channel_split` 返回 outs 列表）。别名 `layout_*` 指向同名 helper。

```python
import xmnpu_layout_ops as LO

LO.channel_pad(ctx, src, dst, n, h, w, c_in, c_pad, dtype="f16", src_c=None)
LO.channel_slice(ctx, src, dst, n, h, w, c_in, c_out, ch_off=0, dtype="f16", src_c=None)
LO.channel_concat(ctx, srcs, dst, n, h, w, cs=None, dtype="f16",
                  src_cs=None, dst_c=None, dst_offsets=None)
LO.channel_split(ctx, src, outs, n, h, w, c_in, parts, dtype="f16", ch_offsets=None)
LO.transpose_nhwc_nchw(ctx, src, dst, n, h, w, c, dtype="f16", src_c=None)
LO.transpose_nchw_nhwc(ctx, src, dst, n, c, h, w, dtype="f16", dst_c=None)
LO.pixel_shuffle_nhwc(ctx, src, dst, n, h, w, c_out, r, dtype="f16", src_c=None)
LO.zero_pad_hw(ctx, src, dst, n, h, w, c, pt=0, pb=0, pl=0, pr=0, dtype="f16", src_c=None)
LO.zero_pad(ctx, src, dst, n, h, w, c_in, c_out, pt=0, pb=0, pl=0, pr=0, dtype="f16", src_c=None)
LO.transpose(ctx, src, dst, dims, perm, dtype="f16")
```

典型用法（super_res 尾部：Conv 9ch 物理 C=16 → 3x pixel shuffle → packed 1ch → pad 到 16）：

```python
ctx = types.SimpleNamespace(nodes=[], inputs=[], outputs=[])

# conv 输出物理 [1,224,224,16]，逻辑 9 通道
LO.pixel_shuffle_nhwc(ctx, "conv4", "ps", 1, 224, 224, c_out=1, r=3, src_c=16)
# ps: [1,672,672,1] (packed)；若下游 conv 需要 C%16==0:
LO.channel_pad(ctx, "ps", "ps_pad", 1, 672, 672, c_in=1, c_pad=16)
```

通道操作示例（逻辑 5ch 物理 16 + 逻辑 9ch 物理 16 → 合并成逻辑 14ch 物理 16；或 NHWC↔NCHW）：

```python
LO.channel_pad(ctx, "x5", "p16", 1, 8, 8, c_in=5, c_pad=16)            # 5->16 (pad 0)
LO.channel_slice(ctx, "x16", "s9", 1, 8, 8, c_in=16, c_out=9, ch_off=4)
LO.channel_concat(ctx, ["a", "b"], "cat", 1, 8, 8, cs=[5, 9],
                  src_cs=[16, 24], dst_c=16)                            # 5+9=14ch, 物理16
LO.channel_split(ctx, "x16", ["o0", "o1"], 1, 8, 8, c_in=16, parts=[4, 12])
LO.transpose_nhwc_nchw(ctx, "x", "nchw", 1, 8, 8, c=16, src_c=16)
LO.transpose_nchw_nhwc(ctx, "nchw", "nhwc16", 1, 16, 8, 8, dst_c=16)
LO.zero_pad_hw(ctx, "x", "xp", 1, 8, 8, c=16, pt=1, pb=1, pl=1, pr=1, src_c=16)
```

注意：
- `channel_concat`/`channel_pad`/`zero_pad` 的 `dst` 应为**新 buffer 名**（依赖 copy2d 零初始化补零；
  若同一 dst 之前被 gather 写过 init 会变 0x55）。多源 concat 写同一 dst 是允许的（copy2d 间经
  `copy_last` 串边）。
- `channel_slice` 的 `c_in` 即源物理行 stride；若源逻辑通道少于物理行宽，传物理行宽（如 16）。
- `pixel_shuffle_nhwc` 输出 packed `c_out`，需要 16 对齐时再 `channel_pad`。
- `transpose_nchw_nhwc` 的 `dst_c` 用于直接零填充到 16 对齐。

## 6. 图编译器接入（GC 最小 hunk）

`tools/xmnpu_graph_compiler.py`（md5 `d2ee7ee032025851cc84b36139615a84`，1646 行）：
- line46 `import xmnpu_layout_ops as LO`
- line477（`def compile_graph(ir):` 后首行）`ir = LO.expand_ir(ir)`
- line1001（`def interpret(ir, compiled):` 的 docstring 后）`ir = LO.expand_ir(ir)`
- 随后紧跟 kc-asm/task-39 的 `import xmnpu_kernels_pool as PL`（line47）与 `ir = PL.expand_ir(ir)`
  （lines 478/1002）。两者互不识别对方节点、顺序无关：LO 只产出 copy2d/gather，PL 只处理 pool 节点。
- 未改其他分支/文件末尾；无需新常量、新节点分支。

## 7. 测试证据

命令：
```bash
tools/mlvenv/bin/python tools/test_xmnpu_layout_ops.py --local-only
tools/mlvenv/bin/python tools/test_xmnpu_layout_ops.py --verify        # 真机，持锁+timeout
tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/xmnpu_layout_ops/*/plan.xkg \
    artifacts/xmnpu/tile/elfs/demo_add_{f16,f32,u8}_copy.elf \
    artifacts/mac-analysis/kernels/elf30_gatherFloat.elf --allow-waiver --summary
```

- 本地：**30/30 PASS**（`LOCAL RESULT 30/30`；独立 numpy 字节参考 vs `GC.interpret` 展开后结果，
  含输出 buffer 尾部 fill 校验：copy2d→0x00、gather→0x55；以及 `--api` 的 11 op helper 冒烟与错误诊断）。
- 真机：**30/30 PASS**（`DEVICE RESULT 30/30`）。流程：runner `tools/npu/out/xmnpu_kgraph_run` 与 4 个既有
  ELF 推送到 `/data/local/tmp/fsr4_npu/xmnpu/layout/`，每用例在子目录执行，命令经
  `su -c "{ flock -x 0; cd <case> && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 timeout 20 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. ...; } 0< /data/local/tmp/fsr4_npu/.devlock"`。
  每用例输出整 buffer 与 host interpret 逐字节相等。
- 覆盖用例（25 基础 + 5 大用例）：
  `chpad_f16/src_c/i8/f32`、`chslice_f16/unaligned_u8`、`chconcat_f16/offsets_f16`、`chsplit_f16`、
  `tnhwc_nchw_f16`、`tnchw_nhwc_f16/f32`、`ps_r2_c16_f16`（K=32 fast）、`ps_r3_c1_pad_f16`（super_res
  形状，src_c=16）、`ps_r2_c32_fallback_f16`、`ps_r2_c64_fallback_f16`（fallback 分块/双 chunk）、
  `ps_r1_f16`、`ps_r2_c8_i8_sha`、`zp_hw_f16/i8`、`zp_combined_f16`、`transpose_3d_f16`、
  `transpose_4d_perm_f16`、`chain_pad_ps_pad_tr_f16`、`chain_roundtrip_f16`；
  大用例：`big_64x40_chpad_f16`（80 KB）、`big_64x40_concat_f16`（160 KB，last-row out_bytes）、
  `big_64x40_slice_f16`（40 KB）、`big_64x40_nhwc_nchw_f16`（16 copy2d，80 KB）、
  `big_superres_ps_r3_f16`（[1,224,224,16]→[1,672,672,1]，672 gather 节点，输出 903,168 B、
  buffer 907,264 B，真机 PASS）。
- preflight（kc-guard `tools/xmnpu_preflight.py`，`--allow-waiver --summary`）：
  `PASS targets=34 (plans=30 elfs=4) unwaived_errors=0 unwaived_warnings=0 waived=1535 missing=0`；
  4 个复用 ELF 均在 baseline pinned 白名单（`demo_add_f16/f32/u8_copy.elf`、`elf30_gatherFloat.elf`）。
  kc-guard 已独立复跑并记录在 `notes/xmnpu-guard.md §9.7.1`（allow_waiver=False 时 18 个 unwaived
  ERROR 全部来自既有 ELF 的 ISA/SYNC policy findings，非 layout plan 问题）。
- 回归：本地 QA `artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS**（33.9s）；
  `test_xmnpu_conv_graph --local-only` 12/12、`test_xmnpu_onnx_conv` 9/9、`test_xmnpu_onnx_qconv` 19/19、
  `test_xmnpu_elem --local-only` OK、`test_xmnpu_dense_cvt --local-only` OK、`test_xmnpu_gather_graph`
  8/8 PASS。

## 8. 已知限制与后续

- 未把 layout 节点接到 ONNX 前端语义（不在本任务写范围）；由 kc-ir lowering 调用 helper 生成节点。
  一旦某模型的 reshape/transpose 不匹配已覆盖的 pixel shuffle/通道模式，`layout_transpose` 可作小张量
  fallback（受 4096 节点上限与 6D+ 大张量性能限制）。
- NCHW 逻辑输入/输出仍在 host（kc-ir 的 lowering 填充/取回逻辑），图内全 NHWC 物理布局。
- `layout_transpose` 仅支持相邻 swap `I<=65535` 的任意 perm 分解；大尺寸非 NHWC/NCHW 的
  permute 建议在 lowering 层拆分为专用节点或先在 host 处理。
- gather 的 K=32 为保守上限（真机已测），K>32 用 fallback 分块（节点数增多）；如未来确认真机支持
  更大 K 可提高 `MAX_K` 并加用例。
- 高层节点目前不直接做 dtype 转换（只搬运位模式）；f32→f16/f16→f32 用 dense_cvt/stock_quant 等。
