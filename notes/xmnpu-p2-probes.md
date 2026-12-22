# xmnpu P2 探针笔记（task-75：ABI 槽位 / 静态多描述符 / ALU 计数循环）

> 状态：**阶段 1 本地闭环 + 阶段 2 P-M1-loop 真机 PASS（06:20）+ 阶段 3
> P-L1-pack 真机 FAIL（07:05 单次）+ 阶段 3b P-L1-pack-v2 guard 批准后真机
> FAIL（08:32 单次，输出与 v1 逐字节相同 → 单核多 pass 路线停用）+ 阶段 3c
> 每行独立单 pass 回退（scalar / rowparam）**真机两组合单次 PASS（09:51/09:53，
> 1024/1024 bit-exact；preflight `--template-policy` PASS unwaived=0 waived=48；
> 本地 147/147、QA 26/26）**，详见 **`notes/xmnpu-p2-rowfallback.md`**（含 GC
> 集成设计最小 hunk 建议）**（2026-12-22 10:05，kc-elem）。
> P-M1-loop 在 lead 窗口内经 kc-guard APPROVED/入册后单次真机运行成功，与 numpy
> 参考**逐字节一致**（§4.2）；P-L1-pack 在 kc-guard 落 `multi_tma_pass_v1` 模板 +
> 白名单后单次真机运行 **FAIL**：输出全等于 pass0 公式 `f0(x)`（4 行 1024 f32 全中），
> pass1 未生效（§4.2b）；离线根因：pass0 的 SYNC7/SYNC3 后跟 pass1 代码，违反 stock
> 不变量（686 核中 2521/2521 个 SYNC7 后紧跟/经 SYNC3 紧跟 `d4c/06`，多段内核只在
> 最终段尾出现一次 SYNC7）。`multi_tma_pass_v2`（中间 pass 到 a20 即止，仅末
> pass 发射 SYNC7/SYNC3 紧接 stock suffix `d4c/06`）经 kc-guard2 落契约 + SHA
> 入册后在 lead 放行窗口**真机单次 FAIL（08:32）**：输出 4096B sha
> `e5c991dedeb012f395a674abce1fd015ffb183e5ce547fc69317ed832547847e` 与 v1 **逐字节相同**（row1/row3 仍为 f0），证明“仅在末段发
> sync7+sync3”仍不能让 pass1 生效；**单核多 pass 路线停用**，kc-guard2 已
> fail-closed 冻结 v1/v2 ELF/plan。按 lead 08:38 指示回退**每行独立单 pass 节点**
> （§4.6）：`pl1_row_scalar.xkg` / `pl1_row_param.xkg` 离线构造 + interpret 对拍
> expected 逐字节一致；本地测试 **146/146 PASS**（09:51 设备 PASS + manifest/
> 负例断言更新后 **147/147**）；**09:51/09:53 真机 scalar+rowparam 单次 PASS**
> （见 §4.6 与 `notes/xmnpu-p2-rowfallback.md`）。
> 阶段 0 的三个草稿（展开参考 `ProbeAluRepeatN3`、box=768
> 的 `ProbePackRowF32`、4 描述符 `ProbeTwoRowF32`）已从产物与脚本中撤除（见 §7
> 历史）；当前只有两个具名探针：**P-M1-loop**（`aluLoopProbe`）与 **P-L1-pack**
> （`ProbePackRowF32`，box≤512 降级版）。
> 相关：`notes/xmnpu-p2-loop-research.md`（调研/方案）、
> `notes/xmnpu-p2-loop-semantics.md`（kc-asm 循环语义与 prototype）、
> `notes/xmnpu-p2-tileir-interface.md`（kc-ir 接口稿，已评审 §8）。
> 产物：`tools/xmnpu_kernels_p2probe.py`、`tools/xmnpu_p2_probes.py`、
> `tools/xmnpu_p2_rowfallback.py`、`tools/test_xmnpu_p2_probes.py`、
> `artifacts/xmnpu/p2probes/`（5 ELF + 5 plan + p.bin + expected/input + manifest
> 可重生成；另含设备证据 `device_pm1_out.bin` / `device_pm1.log` /
> `device_pl1_out.bin` / `device_pl1.log` / `device_pl1_v2_out.bin` /
> `device_pl1_v2.log` / `device_rf_scalar_out.bin` / `device_rf_scalar.log` /
> `device_rf_rowparam_out.bin` / `device_rf_rowparam.log` 与
> `row_fallback_preflight.txt`，emit 不清理）。

## 0. 阶段 1 结论（可直接用于排期/审阅）

1. **P-M1-loop（计数循环，ALU-only）已落地并通过全部本地检查与 preflight**：
   `aluLoopProbe` 由 `xmnpu_kernels_p2probe.py` 从 `copykernel_asm` 骨架重建，与
   kc-asm task-74 原型**逐字节一致**：48 words / 1696 B / sha256
   `6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2`。
   plan `pm1_alu_loop.xkg` 为 VMEM 节点（`arg=ptr:out arg=ptr:in arg=u64:8`，无
   extra → 默认 launch block=128/dispatch=1/traversal=1/shared=0x20000）；语义
   `out[i]=float32(i+1)`（i<len，尾部保持 0）。`xmnpu_preflight --template-policy
   --allow-waiver` **PASS**（0 errors、0 waived，仅 1 条 INFO CFG_SEMANTICS_ASSUMPTION）
   → **无需新模板**；kc-guard 06:14 APPROVED 并登记 `REVIEWED_P1_ELF_SHA256`；
   **06:20 真机单次 PASS**（`StreamSync=0 DeviceSync=0`，1.206 ms，out 4096B 与
   expected 逐字节一致、前 8 f32=1..8、其余 0；boot_id 不变/root 正常，见 §4.2）。
2. **P-L1-pack（3 描述符、box=512、2-pass 单缓冲 in-place）已本地落地**：
   `ProbePackRowF32`，构造 156 words / ELF text 160 words（128B 对齐补 4 words）/
   2608 B / sha256 `f339c7137e58a00b0b27004245f0a764f33bb5a5dbc9571fab15bd4acb5a3481`。
   W=256、R=4、stride=512、box=512、dispatch=2（每块 2 行 = 512 个 f32 连续），
   3 个 TMA 描述符（gid0/1/2）**都指向同一缓冲 `t`**（in-place）；pass0
   `a*p6+p7`（偏移 0），pass1 `a*p7+p6`（偏移 +1024 B）只覆盖 C 窗口后半，
   保留 pass0 的 row0，尾部 stock TMA store（box=512）写回两行；p6=1.5
   (`0x3FC00000`, slot6)、p7=-0.25 (`0xBE800000`, slot7)。
   plan `pl1_desc_pack.xkg`：3×`arg=tma:t:3:0/1/2:512,2,1:512,2,1,1:512,1,1,1` +
   `arg=u32:1069547520 arg=u32:3196059648 arg=u32:0 block=512 dispatch=2
   traversal=0 shared=0x20000`。
   预检 **FAIL**（7 条 errors，见 §4）：stock 固定位 ISA_SYNC/ISA_CTRL（新 SHA 未入
   白名单）+ 多 pass body 超出 `tma_pointwise_v1` 语法 → 已向 kc-guard 申请新模板
   契约 `multi_tma_pass_v1`/复核 + 白名单。
3. **本地检查 88/88 PASS（默认 local-only）**：`tools/test_xmnpu_p2_probes.py`
   （默认仅本地、不访问 adb；`--device`/CLI 门禁拒绝）；新增阶段 2/3 断言：
   `PM1_DEVICE_RESULT`、`PACK_TEMPLATE`、`stage_status()`、设备验证过的
   `pm1_alu_loop.xkg` sha256=`4aa73f93…a877` 与待模板 `pl1_desc_pack.xkg`
   sha256=`88de6223…eb8c` 字节锁定；`xmnpu_p2_probes.py
   --selftest/--refcheck/--emit/--dump/--status` 全 PASS；`--emit` 幂等并清理
   阶段 0 遗留文件（保留设备证据文件）。
4. **真机动作（两次单次）**：06:20 P-M1-loop 在 lead 放行窗口内执行 1 次，持
   `.devlock`、timeout 15s、launch 按批准范围（len=8/block=128,1,1/dispatch=1,1,1/
   traversal=1），PASS；07:05 P-L1-pack（kc-guard `multi_tma_pass_v1` 模板落地 +
   白名单后，lead 窗口放行）执行 1 次，**FAIL**：输出 4096B sha256
   `e5c991de…47e`，4 行全部等于 pass0 的 `f0(x)=1.5x-0.25`，row1/row3 应为
   `f1(x)=-0.25x+1.5`（expected sha `5dd41c78…dd8`）；`StreamSync=0 DeviceSync=0`、
   `instantiate 0.326 ms / launch 1.042 ms`，前后健康正常（boot_id 不变、root 在），
   详见 §4.2b。`--device` 默认仍
   拒绝（阶段 1 门禁保留；阶段 2 harness 草稿 `/tmp/kc_elem_work/p2_stage2.py`
   需 `--allow-device` 显式开关，未入库）。
5. **阶段 3b/3c 现状**：`multi_tma_pass_v2` 08:32 真机单次 FAIL（输出与 v1 相同）；
   **阶段 3c 回退已离线完成**——每行 1 个独立单 pass `tile_pointwise` v1 节点
   （scalar / rowparam 两模式；x/y 行 `subbuf` 别名；serial edges）：
   - scalar：`row_affine_f32_w256.elf` sha `d3568187…114c`（kernel
     `tile_7c787be4d3`，expr `a*p6+p7`，W=256/R=1，params [6,7]）+ plan
     `pl1_row_scalar.xkg` sha `7aaf2bc9…379d`；`xmnpu_preflight --allow-waiver
     --template-policy` **PASS**（0 errors；stock 固定位 findings 按
     `tileir_pointwise_v1` 结构契约 waived=11，plan waived=11）；
   - rowparam：`row_param_affine_f32_w256.elf` sha `c25b43fb…cac9`（kernel
     `tile_7148b066d6`，expr `a*rp0+rp1`，W=256/R=1，kW=2，TMA desc1=P box=2）+
     plan `pl1_row_param.xkg` sha `f8531119…c6f95` + `pl1_row_param.p.bin` sha
     `f2341617…afd5e`；interpret 对拍 expected 一致；preflight 目前 **FAIL**：
     `TEMPLATE_BODY: offset setup uses_a=True/uses_b=False disagrees with load T
     set [8, 9]`（guard `tileir_pointwise_v1` 尚未识别 rowparam 的 T=9 参数载入；
     已请 kc-guard2 扩展/入册，见 §4.6/§7）。
   两模式 `interpret` 输出均与 `pl1_desc_pack.expected.bin`（sha `5dd41c78…dd8`）
   逐字节一致；均 **device NOT RUN**，等 kc-guard2 复核/入册 + lead 窗口。
   `--device` 仍默认拒绝。

## 1. ABI / 描述符槽位证据（阶段 0 调查，仍有效）

来源：`notes/xmnpu-isa-tile-smem.md` §1.2/§3、`notes/xmnpu-param-abi.md`、
`notes/xmnpu-p2-loop-semantics.md`、stock ELF 字节（`artifacts/mac-analysis/kernels/elf23_DequantAdd.elf`、
`elf27_FA_OAddFP16.elf`、`elf14_AtmSmoothKernel.elf`）、`tools/xmnpu_elf.py`/`xmnpu_asm.py`。

- `.k_arg` inline 参数按 slot 号预载 s0..s7；**slot≥8 不预载**；u64 占 2 个 inline
  word（slot s, s+1），u32 占 1 个 word。u32 运行时标量仅 slot6/7 可稳定取到
  （`602/14 mode=0` 读取 s[slot]；`_presave_words` 把 s6/s7 搬到 v13/v14）。
- 长度/控制类参数必须是 **u64 在 slot4**：`0xd02/13` 硬编码 word4（`low=0x6004/0xc004`），
  即 copyKernel 计数循环的 `len` 在 slot4；4 描述符探针的 slot8 从未验证。
- 描述符绑定对（stock DemoAdd、unaryABSFloat 与 TileIR v1 生成核一致）：
  `c00/50 reg=Rs low=0x800+slot` 读 inline 槽；`c00/20 reg=k low=0x20800+slot`
  安装/绑定（prefix 内绑定 desc0→窗口 A、desc1→窗口 B；suffix 内绑定 desc2→窗口 C）。
  `c00/20` 的 reg 字段在 stock DequantAdd 5 描述符中各异（29/60/35/19/8）→ 不是
  固定槽号；含义仍未完全解（本阶段探针不复用 4/5 描述符，不依赖 slot8）。
- 窗口/偏移模型：`a00/a20 low = (b3<<24)|0x100000|(T<<12)`，T = 偏移向量 vreg 索引；
  偏移值所在窗口决定访问的 SMEM 窗口（A=0x0000, B=0x2000, C=0x4000；各 8KB）。
  TileIR v1：A→v8 偏移 0+i*ea；B→v9 偏移 0x2000+i*ea；C→v10 偏移 0x4000+i*ec；
  rowparam 借 B 窗口 v9=0x2000+4*idx。
- 模板结构（`xmnpu_tileir.py`）：`stock_words()` 112 words，`PREFIX_LEN=55`、
  `SUFFIX_START=68`；生成核 = `_presave_words(slots) + prefix[0:55] + body +
  suffix[68:112]`。`_presave_words([6,7])` = 9 words（v15=0, sync, v13+=s6, sync,
  v14+=s7, sync, s6=0, s7=0, sync）。`A.build_elf` 把 kernel text 对齐到 128B
  （156→160 words 等）。
- 运行时参数串（plan `node ... arg=...`，顺序即 push 顺序）：TMA
  `arg=tma:BUF:FMT:GID:P1:P2:P3`，u32 `arg=u32:bits`；f32 `fmt=3`；P1=`stride,R,1`、
  P2=`stride,R,1,1`、P3=`box,1,1,1`。guard 的 `tma_pointwise_v1` meta 期望
  `.k_arg=000302030403060207020802`（3 描述符 slot0/2/4 + u32 slot6/7 + 末尾 0x0208）。

## 2. 阶段 1 探针构造器与产物

文件：
- `tools/xmnpu_kernels_p2probe.py`：
  - `build_pm1_alu_loop(out_dir, write)` → P-M1-loop `aluLoopProbe`：
    `A.copykernel_asm(elem_bytes=4, stride=4, pre_prologue=[movi_v(4,0),
    movi_v(12,0x3F800000), sync()], pre_store=[vec_binary(0x01, reg=4, src_a=4,
    src_b=12), sync(), vec_move_512(reg=0, src=4)])` + `kernel_def(..., sreg=16,
    vreg=16, arg=make_arg([0,2,4], dtype=3))` + `build_elf([kd],
    module_name='kc.alu.loop.mida')`；断言 sha == 原型、48 words/1696 B；meta 含
    `args`、`launch`、`k_arg`、`prototype_sha256`。
  - `pm1_loop_args(length=8)` → `["arg=ptr:out","arg=ptr:in","arg=u64:%d"]`（1..1024）。
  - `build_pl1_desc_pack_f32(rows, width=256, n_pass=2, stride=None, p6_bits=0x3FC00000,
    p7_bits=0xBE800000, out_dir=None, write=True, in_place=True)` → P-L1-pack
    `ProbePackRowF32`：强制 `n_pass==2, width==256, rows 偶数≥2, stride==512,
    Rblk=rows//2≤65535`；expr0=`add(mul(ld("a"),param(6)),param(7))`，expr1 交换
    param6/7；words=`_presave_words([6,7])` + stock prefix 55 + body 48（两段
    `_pass_body`，第二段 base=+1024 B 加在 A/C 偏移）+ stock suffix 44；
    3 TMA args（同 `t`，gid0/1/2，P1/P2/P3=`512,Rblk,1`/`512,Rblk,1,1`/`512,1,1,1`）
    + `arg=u32:p6_bits arg=u32:p7_bits arg=u32:0`；meta 含 `words/total_words/
    elf_text_words=160/sha256/args/tma/buffers/buf_bytes/exprs/pass_base_bytes` 等。
  - 参考：`ref_pm1_alu_loop_out(length=8, buf_bytes=4096)`、
    `ref_pl1_pack_f32(x, p6, p7, width=256)`、`bits_to_f32(bits)`、
    `ref_pm1_alu_repeat`、`ref_affine_f32`（阶段 0 保留）。
  - 阶段 0 保留但不发射：`make_alu_repeat_func`/`build_pm1_alu_repeat_ref`
    （ProbeAluRepeatN3，`write=True` 时仍可生成，但 emit 脚本不调用）、
    `build_pl1_two_row_f32`、`bind_desc_pair`、`KERNEL_ARG_4DESC`。
- `tools/xmnpu_p2_probes.py`：`--selftest`（3 构造器结构断言）、`--refcheck`
  （`pm1_loop_ref/pm1_ref/pack_ref/pack_io` 全 PASS）、`--emit DIR`（清理旧产物、
  写两 ELF + 2 plan + expected/input + manifest）、`--dump DIR`（a00/a20/c00/d60 位置
  摘要）、`--device`（**拒绝**，阶段 2）。`pack_io()` 用 `default_rng(20261222)` 生成
  确定性输入/期望（各 4096 B）。
- 产物 `artifacts/xmnpu/p2probes/`：

  | probe | kernel | ELF sha256 | words (构造/ELF) | ELF |
  |---|---|---|---|---|
  | P-M1-loop | aluLoopProbe | `6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2` | 48 / 48 | `probe_aluLoopProbe_6502085dd8.elf` |
  | P-L1-pack | ProbePackRowF32 | `f339c7137e58a00b0b27004245f0a764f33bb5a5dbc9571fab15bd4acb5a3481` | 156 / 160 | `probe_ProbePackRowF32_f339c7137e.elf` |

  plan/数据：`pm1_alu_loop.xkg` + `pm1_alu_loop.expected.bin`（4096 B）；
  `pl1_desc_pack.xkg` + `pl1_desc_pack.input.bin` + `pl1_desc_pack.expected.bin`
  （各 4096 B）；`manifest.json`（`stage="stage-1-local-verified-device-pending"`,
  `device_verified=false`）。两 ELF 不是 tileir `write_tile_elf` 产物，无
  `.recipe.json`。

  复现：
  ```bash
  tools/mlvenv/bin/python tools/xmnpu_p2_probes.py --selftest --refcheck \
      --emit artifacts/xmnpu/p2probes --dump artifacts/xmnpu/p2probes
  tools/mlvenv/bin/python tools/test_xmnpu_p2_probes.py
  tools/mlvenv/bin/python tools/xmnpu_preflight.py \
      artifacts/xmnpu/p2probes/*.xkg --summary --allow-waiver --template-policy
  ```

## 3. 两个探针的精确结构（供 kc-guard / kc-asm 审）

### 3.1 P-M1-loop（aluLoopProbe，48 words）
- `copykernel_asm` 骨架（`notes/xmnpu-p2-loop-semantics.md` §4）：word4 = u64 计数
  （len，由 plan `arg=u64:8` → slot4/5），`d02/13` 读 word4 → s250；初始 s250=len-1?
  骨架自带递减/比较/分支（`d00/21`、`d00/13`、`d4c/02` 等，kc-asm 已验证）；
-  body 为我方 `pre_store`：`v4 = v4 + v12`（f32 `602/01`，v12=1.0，
  `pre_prologue` 置 v4=0, v12=1.0 + sync）→ `vec_move_512(v0, v4)`（vreg 搬运
  v0←v4）→ sync；随后每轮 VMEM 4B store（`820/00`，b4=0x00）写 1 个 f32 元素到
  `out` 指针并按 `stride=4` 字节推进指针（`ptr:out`），`in`（`ptr:in`）未用。
  这与 `notes/xmnpu-p2-loop-semantics.md` §5 一致：`pre_store` 在 store 前执行，
  预期对 `out[i]` 写第 i 轮计数（1-based，含首轮），须真机对拍确认。
- 语义：`out[i]=float32(i+1)`（i=0..len-1）；`out` 其余元素保持 plan `zero` 初始
  0；不改 `in`。VMEM 节点（无 TMA/窗口），默认 launch block=128（128 线程各跑同
  一循环但行索引不同）、dispatch=1、traversal=1、shared=0x20000。`out` 4096 B
  → 1024 f32；`len=8` 只写前 8 个。
- 预检：PASS（0 errors/0 waived，1 INFO `CFG_SEMANTICS_ASSUMPTION`）。
- 注意：沿用的是 kc-asm 原型（含 `d4c/02` 回跳、`d00/21`/`d00/13`/`d00/20` 计数
  指令、`d02/13 word4`）；`copykernel_asm` 不含 stock DemoAdd prefix/suffix，所以
  没有 stock policy-only 的 ISA_SYNC/ISA_CTRL 错误。真机执行前仍需 lead 放行；
  若 guard 要求新模板/SHA 入册，请给出 name/约束。

### 3.2 P-L1-pack（ProbePackRowF32，构造 156 / ELF 160 words）
- 目标：**不改 TMA box≤512 约束**（lead/kc-asm 前置条件），用同一 3 描述符与 in-place
  单缓冲 `t`（4096 B = 4×256 f32）做 2 行/块打包：`dispatch=2`（block0→行0/1，
  block1→行2/3）。
- TMA：desc0/1/2 都指向 `t`，gid0/1/2；P1=`512,2,1`（stride=512 elems, Rblk=2），
  P2=`512,2,1,1`，P3=`512,1,1,1`（box=512 f32 = 2 行×256）。prefix 绑定 desc0→A
  窗口、desc1→B 窗口（B 未被 body 使用，仅加载），suffix 绑定 desc2→C 窗口并执行
  box=512 的 TMA store 写回 `t`。block b 的 A 窗口内容预期为 `t[512b .. 512b+511]`
  （即两行连续；依赖 TMA 行起点=blockIdx*stride 的已验证语义）。
- body（48 words）= 两段 `_pass_body`（各 24 words）：
  - pass0：`movi_v(1,0)` + RAMP；v8=4i（A 偏移 0..2044 B）；v10=0x4000+4i（C 偏移
    0..2044 B）；`a00 T=8 reg=1`（读 A 窗口）；sync；`mul v1,v13`（`a*p6`）；
    `add v1,v14`（`+p7`）；sync；`v0 = v10+0`；`a20 T=0 reg=1`；SYNC7；SYNC3。
  - pass1：重新 `movi_v(1,0)`+RAMP；v8=4i+1024（A 偏移 1024..3068 B，即元素
    256..767）；v10=0x4000+4i+1024（C 偏移 0x4400..）；`a00 T=8`；sync；
    `mul v1,v14`（`a*p7`）；`add v1,v13`（`+p6`）；sync；`v0=v10`；`a20`；SYNC7；
    SYNC3。
  - 净效果：C 元素 0..255（row0）= `x*p6+p7`（pass0 写后不被 pass1 覆盖）；C 元素
    256..511（row1）= `x*p7+p6`（pass1 覆盖 pass0 的 row1 结果）；C 元素 512..767
    写的是 A 中 box 外数据（越界/旧值），但 TMA store box=512 只写回元素 0..511，
    应被忽略。**未验证点**：同 C 窗口两段 store 前只保留一段（pass0 的 C[0..255]
    在 pass1 后是否仍有效）、pass1 A 偏移越出 box（元素 512..767）读值安全性、
    single-shot suffix TMA store 是否看到 body 结束后的 C 窗口。
- p6/p7 经 `_presave_words([6,7])` 搬到 v13/v14（slot6/7 u32 bits）；
  `pl1_desc_pack.xkg` extra=`block=512 dispatch=2 traversal=0 shared=0x20000`。
- ELF 结构摘要（dump）：a00 于 [72,98]、a20 于 [83,109]、c00 于 [23,24,45,46,
  118,119]（3 对绑定）；d60 于 [1,3,5,8,28,48,60,61,62,75,80,84,85,101,106,110,
  111,123]（含 presave 4 条、stock prefix/suffix 与 body 同步）。

### 3.3 已撤除的阶段 0 草稿（历史，不再发射）
- `ProbeAluRepeatN3`（a*p6^3 展开参考）：阶段 0 预检 PASS（11 waiver）；体积大且
  已被计数循环原型取代，emit 时清理。
- `ProbePackRowF32` 旧版（box=768、p6=1.5、p7=0）：box>512 无先例且 guard 拒绝，
  被 box=512 2-pass 版取代（同名不同 SHA，旧 ELF 已清理）。
- `ProbeTwoRowF32`（4 描述符 slot8 + body 内第 4 对 c00）：`.k_arg` slot8 dtype3
  与 c00/20 reg 语义未验证，guard 报 TEMPLATE_META/TEMPLATE_OP；已撤除。

## 4. 阶段 1 离线预检结果（证据）

命令：
```bash
tools/mlvenv/bin/python tools/xmnpu_preflight.py \
  artifacts/xmnpu/p2probes/*.xkg --summary --allow-waiver --template-policy \
  --json-out /tmp/p2_stage1_preflight_tp.json
```
结果（`--template-policy --allow-waiver`，2 plan + 2 ELF）：
- `pm1_alu_loop.xkg` / `probe_aluLoopProbe_6502085dd8.elf`：**PASS**（0 errors、
  0 waived；ELF 仅 1 条 INFO `CFG_SEMANTICS_ASSUMPTION` = CFG 用 PC-relative
  `pc+s20*8` 假设，与既有笔记一致）。
- `pl1_desc_pack.xkg` / `probe_ProbePackRowF32_f339c7137e.elf`：**FAIL**；preflight
  摘要 `unwaived_errors=7`（去重行），codes：`ISA_SYNC_UNVERIFIED`、
  `ISA_CTRL_UNVERIFIED`、`TEMPLATE_BODY`、`TEMPLATE_OP`、`TEMPLATE_SYNC`。
  ELF findings（7 条）：
  1. `ISA_SYNC_UNVERIFIED` at `0xe0`：sync `b4=0x2 reg=0 low=0 b5l=0x1` —— stock
     prefix word19（生成核 word28）的 d60/02 b5l=1 变体（stock 固定位亦有 word48、
     word123 等）；guard 文档只认可 `d60/01 b5l=1`，故 stock 模板固定位属白名单
     豁免类。
  2. `ISA_CTRL_UNVERIFIED` at `0x1f8`：`d4c/06` control form（stock suffix 的
     G-03 未解码固定位）。
  3. `TEMPLATE_BODY`：`unexpected a20 store in expression at idx 19`（第 2 段的
     a20 出现在 expression 段；`tma_pointwise_v1` 只允许 epilogue 一个 store）。
  4. `TEMPLATE_OP`：`unknown/unverified instruction in expression idx 23
     (op=0x602 b4=0x33 low=0x1100 reg=0x0 b5l=0xf)`（第 2 段重新 RAMP_WORD）。
  5. `TEMPLATE_SYNC`：`canonical sync at body idx 16 has no preceding CVT flush to
     terminate`（第 2 段开头 sync 后无 CVT 就接 RAMP/ALU；guard 的 body 状态机按
     单 pass 设计）。
  6. `TEMPLATE_SYNC`：`sync7/sync3 at body idx 20 is only allowed in the epilogue
     tail`。
  7. `TEMPLATE_SYNC`：同上 at body idx 21。
- plan `pl1_desc_pack.xkg` 重复同一 ELF 的 findings（preflight 汇总对 plan/ELF
  各自计数）。

结论（已发 kc-guard 复核请求）：
1. P-M1-loop 不需要新模板/特殊豁免（PASS）；只需 lead 放行 + （若真机校验要求）
   SHA 入 `REVIEWED_P1_ELF_SHA256`。
2. P-L1-pack 需要新模板契约（建议 **`multi_tma_pass_v1`**）或 guard 对多 pass body
   的显式配方：允许 body 内 ≥2 段 `[RAMP/sync/ALU/a20/SYNC7/SYNC3]`（仍强制 stock
   prefix/suffix、3 描述符 meta、TMA 参数形状 box≤512、a20/sync 配方）；并需 SHA
   入白名单（2 条 stock policy-only finding）。
3. 4 描述符/slot8 路线暂不使用（c00 语义未解、模板 meta 需改）；若 P-L1-pack 真机
   失败再回退研究。

### 4.1 kc-guard 复核结论（2026-12-22 06:14，host 实测）

- **P-M1-loop：APPROVED（仅限探针）**。`validate_elf(probe_aluLoopProbe_6502085dd8.elf)`
  0 ERROR / 0 WARN + 1 INFO `CFG_SEMANTICS_ASSUMPTION`；plan `pm1_alu_loop.xkg`
  preflight/guard 0 errors/0 warnings/0 waived。kc-guard 已把该 sha256 登记进
  `tools/xmnpu_guard.py:REVIEWED_P1_ELF_SHA256`（注释：probe-only、device NOT RUN、
  P-L1 未批准；traceability，无 policy finding 故不产生 waiver）；**不需要
  `alu_loop_v1` 模板**（模板契约只用于收紧/豁免 stock policy 位型）。
  **批准范围**：仅 `pm1_alu_loop.xkg`：len=8、block=128,1,1、dispatch=1,1,1、
  traversal=1；真机结果回来前不得泛化到任意 len/block，也不得把该 ELF 当新后端
  默认输出。真机条件：lead 放行 + `.devlock` 持锁 + timeout 15–20s + 对拍
  `out[:8]=1..8`/其余 0；超时/异常立即停，按 AGENTS.md §7 离线分析，不重试。
- **P-L1-pack：暂不 APPROVED / 不能入白名单**。kc-guard 复现 7 条 unwaived errors
  （2 条 stock policy + 5 条 `TEMPLATE_*`）；SHA 白名单只降级 ISA policy finding，
  **不能绕过 TEMPLATE_* 硬错误**。必须先落 `multi_tma_pass_v1` 结构契约（stock
  prefix/suffix 固定、3 TMA meta 与 arg 配对、box≤512、2 段 body 的精确 word
  语法/同步配方、a20+SYNC7/SYNC3 位置、负例拒绝）。kc-guard 将在 task-70/71 收尾后
  落该模板；本窗口只跑 P-M1-loop，P-L1-pack 留待下一窗口。
  静态校验只能证明结构与策略位，不能证明“pass1 覆盖 C[256..511] 时 C[0..255]
  保留 / pass1 越 box 读值安全 / suffix store 看到最终 C”等数据语义，仍需最小真机
  验证。
- 已向 kc-guard 提供 `multi_tma_pass_v1` 结构事实（06:31 完整精确规格见 §4.3）：ELF meta
  `abi=201000013026000018000000`、`info=...07000000`、`arg=000302030403060207020802`
  （TileIR v1 标准 3 TMA + 3 u32）；text = `_presave_words([6,7])` 9w + stock prefix
  55w + body 48w（`tools/xmnpu_kernels_p2probe.py:_pass_body`；**pass0 = words
  64–85（22w，base=0）+ pass1 = words 86–111（26w，base=+1024B）**；早先“2×24w”
  为约数）+ stock suffix 44w + 4w 128B 对齐填充 = 160w。

### 4.2 阶段 2 真机结果：P-M1-loop（2026-12-22 06:20，单次，PASS）

- **放行**：lead 06:19 消息：真机窗口已开（googlenet tileir 真机 PASS、设备健康），
  批准只跑 P-M1-loop 单次真机（严格按 kc-guard 范围：当前 `pm1_alu_loop.xkg`、
  len=8、block=128、dispatch=1、traversal=1；`.devlock` + timeout 15–20s + 单次 +
  前/后健康检查 boot_id/uptime/root；P-L1 本窗口不跑）。
- **执行**（本地预检再次确认 PASS：`unwaived_errors=0 unwaived_warnings=0 waived=0`；
  ELF sha256 `6502085d…22ba2` 与入册一致；脚本 `/tmp/kc_elem_work/p2_stage2.py
  --allow-device --max-seq pm1`，未入库）：
  - 健康前：`state=device root_uid=0 boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a
    uptime=354592.29`；
  - 推 `probe_aluLoopProbe_6502085dd8.elf` + `pm1_alu_loop.xkg` 到
    `/data/local/tmp/fsr4_npu/p2probe`；
  - `su -c "{ flock -x 0; cd REMOTE && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64
    timeout 15 /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run --plan pm1_alu_loop.xkg
    --elf-dir REMOTE --out-file out:out.bin; } 0< /data/local/tmp/fsr4_npu/.devlock"`；
  - 运行 rc=0，adb 端耗时 0.13 s；runner：`midaGraphInstantiate -> 0 (0.207 ms)`、
    `LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (1.206 ms)`、`node n0 kernel=aluLoopProbe
    args=3 dispatch=1,1,1 block=128,1,1 shared=131072 il=1 tr=1`；plan nodes=1 edges=0
    bufs=2；alloc `out req=4096 va=0x1000 init=0`、`in req=256 va=0x2000 init=0`。
  - 健康后：`state=device root_uid=0`，boot_id 相同，`uptime=354592.64`（无重启）；
  - 输出 `out`（4096 B）sha256 `ed2e27076a663527be8c387e42f1971eaf07295bbf00d210a1cbb8069998384e`，
    前 8 个 f32 = `[1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]`，offset≥32 全 0；
    与 `pm1_alu_loop.expected.bin` **4096/4096 字节逐字节一致（BYTE-EXACT PASS）**。
  - 证据文件：`artifacts/xmnpu/p2probes/device_pm1_out.bin`（同 sha）、
    `artifacts/xmnpu/p2probes/device_pm1.log`（完整 transcript）。
- **结论**：kc-asm 的 copyKernel 计数循环骨架（VMEM load/store + `d02/13` u64@slot4
  计数 + `d44/02` 早退 + `d4c/02` 回跳 + tail `d00/21` epilogue）在重建的新 ELF 上
  真机可运行；`pre_prologue` f32 初值与 `pre_store` 的 `v4+=v12` / `v0←v4` 在循环
  体内**确实每轮执行 len=8 次**，且 64-bit 计数/终止正确（无死循环、无超时）；
  `len=8` 截断写前 8 个 f32、其余保持 plan zero 0；f32 `602/01` 向量加与 `512/00`
  vreg 搬运在 VMEM 循环内行为符合预期。**支持 `alu_loop_v1` 沿 stock copyKernel
  骨架路线**（需 guard 模板化后泛化 len/ALU 组合）。
- **未泛化/限制**：仅本 plan（len=8、单次发射、block=128、traversal=1）；
  `out` 后 1016 个 f32 未被测（len>8/更大缓冲）、`in` 未用、无 TMA-in-loop；
  `d00` 仅沿用原版 tail 不明写；P-L1-pack 仍等 `multi_tma_pass_v1` 模板 +
  下一窗口；`--device` 默认仍拒绝，真机必须逐次 lead/guard 放行。

### 4.2b 阶段 3 真机结果：P-L1-pack（2026-12-22 07:05，单次，FAIL）

- **放行**：kc-guard 落 `multi_tma_pass_v1` 模板 + SHA 白名单 `f339c713…3481`、
  preflight PASS（0 errors / waived stock prefix+suffix）后，lead 放行窗口允许
  P-L1-pack 单次真机（`.devlock` + timeout、前后健康、失败保留证据、不重试）。
- **执行**（1 次，params 与批准一致）：
  - 健康前：`state=device root_uid=0 boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a
    uptime=357327.01`；
  - 推 `probe_ProbePackRowF32_f339c7137e.elf` + `pl1_desc_pack.xkg` 到
    `/data/local/tmp/fsr4_npu/p2probe`；
  - `su -c "{ flock -x 0; cd REMOTE && LD_LIBRARY_PATH=... timeout 15
    /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run --plan pl1_desc_pack.xkg
    --elf-dir REMOTE --in-file t:pl1_desc_pack.input.bin --out-file t:out.bin; }
    0< /data/local/tmp/fsr4_npu/.devlock"`；
  - rc=0，adb 端耗时 0.11 s；runner：`midaGraphInstantiate -> 0 (0.326 ms)`、
    `LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (1.042 ms)`、`node n0 kernel=
    ProbePackRowF32 args=6 dispatch=2,1,1 block=512,1,1 shared=131072 il=1 tr=0`；
    `buf t va=0x1000 size=4096 fnv64=a7ca5c42900e3dba changed_vs_0x55=4090`；
  - 健康后：`state=device root_uid=0`，boot_id 相同，uptime=357327.38（无重启）。
  - **结果：FAIL**。out 4096 B sha256
    `e5c991dedeb012f395a674abce1fd015ffb183e5ce547fc69317ed832547847e`
    ≠ expected `5dd41c78bd0b3d8750047faad8930964ab0a6ba6480002a67006c10c57f14dd8`。
  - 逐元素分析（numpy，1024 f32 = 4 行×256）：
    - `out` **全部 4 行 1024/1024 元素 == `f0(x) = x*1.5 + (-0.25)`**；
    - expected：row0/2 = `f0(x)`，row1/3 = `f1(x) = x*(-0.25) + 1.5`；
    - 即 **pass0 公式作用在整窗全部 512 lane×2 blocks，pass1 完全没有生效**
      （不是部分行、不是全 0、不是参数错位：p6=1.5/p7=-0.25 正确写入并按 pass0
      顺序使用）；`--in-file`/`--out-file`/参数均核对无误（runner 显示 args=6，日志
      与 plan sha `88de6223…eb8c`、input sha `e4a2e576…2615` 一致）。
  - 证据文件：`artifacts/xmnpu/p2probes/device_pl1_out.bin`（4096 B，sha 同上）、
    `artifacts/xmnpu/p2probes/device_pl1.log`（sha256
    `44ae08cea8010f8ffa92ef262d37cb2c6a18d25ff16257aed5f442d44506fab2`）。
- **离线根因分析（未再触设备）**：
  1. 实 ELF（160 words）布局：pass0 = word 64..85，**word 84/85 = `sync7;
     sync3`**，随后 word 86..111 是 pass1 代码（`movi_v(1,0); RAMP; ...`）；
     pass1 末尾 word 110/111 = `sync7; sync3`，word 112 = suffix 首字 `d4c/06`。
  2. 全量 stock 语料扫描（`artifacts/mac-analysis/kernels/` 686 个内核，
     `xmnpu_guard._decode_word` 解码）：**所有 2521 个 `sync7`（op 0xd60 b4=1
     b5l=7）都紧跟 `d4c b4=6 low=0`（1794 次）或紧跟 `sync3` 再紧跟 `d4c/06`
     （727 次）**；`sync7+sync3` 相邻对 727/727 后立即是 `d4c/06`；**不存在
     sync7/sync3 之后隔一段代码才出现 `/d4c/06` 的 stock 样本**。
  3. stock 多段内核（如 `elf56_unaryABSFloat.elf`：8 个 a00 + 8 个 a20，
     中间是 `sync(1,0,0,4)` 等，仅结尾 word99/100 一次 `sync7; sync3` → word101
     `d4c/06`；`elf23_DequantAdd.elf` 类似）**不在段间放 sync7/sync3**，只在
     最终段尾放一次，随后由 suffix 的 `d4c/06` 收口。
  4. 结合 v1 注释 "SYNC7+SYNC3 触发 C 描述符 TMA store"：最可能解释是 pass0 的
     `sync7+sync3` 已触发/收敛 epilogue（C 描述符 TMA store 在 pass1 前完成），
     余下 pass1 被跳过或结果未被 store；导致 out=pass0 整窗。二者都指向同一修复：
     **非末段不得发射 sync7/sync3**。
- **修复提案（待 lead/kc-guard 决定，未实现/未生成新 ELF）**：
  - `multi_tma_pass_v2`：pass0..pass_{n-2} 到 `a20` 即结束（去掉末尾 2 条
    sync7/sync3；pass0 22w→20w），仅最后一段 pass 以 `a20; sync7; sync3` 结束并
    紧接 stock suffix 的 `d4c/06`；pass1 后移除原句首多余同步？→ 总 body
    20+26=46w，逻辑 154w，对齐补 6×NOP 到 160w；新 ELF 需 kc-guard 新模板 +
    新 SHA 白名单，之后才允许再次申请 lead 单次窗口。
  - 需 kc-guard 确认模板校验/负例更新（中间段禁 sync7/sync3；末段必须
    sync7+sync3 紧接 suffix d4c/06；其余 pass 语法不变）；可请 kc-asm 佐证
    sync7/d4c/06 语义（非必须；若 v2 仍失败则转单 pass/单行节点，不再真机试错）。
  - 回退方案：每次只做 1 个 pass（v1 `tma_pointwise` 已真机验证）；多行/多 tile
    仍由 kc-ir lowering 展开为多节点/子缓冲别名（已有 v2b/宽行方案）。

### 4.3 `multi_tma_pass_v1` 精确结构/测试要求（阶段 3 本地材料；已发 kc-guard 06:31）

`PACK_TEMPLATE`（`tools/xmnpu_p2_probes.py`）是下列契约的代码化版本，测试
`test_xmnpu_p2_probes.py` 断言其字段；`notes` 与消息 `m09356` 同源。

- **ELF/meta**：kernel `ProbePackRowF32`，text 160 words（156 逻辑 + 4 NOP 对齐
  156–159）；`abi=201000013026000018000000`、`info=000000000000000007000000`、
  `arg=000302030403060207020802`（3 TMA 描述符 slot0/2/4 + 3 u32 slot6/7/8），
  DSMEM=0、align=128B。
- **布局**（words）：`presave=[0,9)`（`_presave_words([6,7])` 逐字节精确）、
  `stock_prefix=[9,64)`（stock DemoAdd 55w 精确）、`body=[64,112)`、
  `pass0=[64,86)`（22w，base=0）、`pass1=[86,112)`（26w，base=+1024B）、
  `stock_suffix=[112,156)`（stock DemoAdd 44w 精确，单个 TMA store box=512 从 C
  输出）、`nop_pad=[156,160)`（4×NOP）。
- **pass 语法**：段首 `movi_v(1,0)` + RAMP `602/33 low=0x1100`；build_offsets
  为 v1 标准 6w 序列（v8=4i、v9=0x2000+4i、v10=0x4000+4i）；允许其后
  `movi_v(11,B)` + `602/14 add reg∈{8,10}`（B∈{0,1024}，base_a==base_c；pass1 对
  v8/v10 各 +1024 共 +4w）；随后恰好 1 条 `a00 T=8 reg=1 low=0x04108000`、f32
  `602` ALU 仅 {mul 0x00, add 0x01, min 0x02, max 0x03} + `movi_v(2,imm)`、
  `sync(1,0,0,4)`、`sync(0x01,0,0,4)`（flush 后）、`movi_v(11,0)+INT_ADD v0=v10+v11`、
  恰好 1 条 `a20 T=0 reg=1 low=0x04100000`、`sync(1,0,0,7)`、`sync(2,0,0,3)`；
  每段以 SYNC7+SYNC3 结束，此前不得有跨段指令；pass0 表达式 `a*p6+p7`，pass1
  `a*p7+p6`（操作数互换）。
- **允许的窗内越 box 语义**：pass1 的 a00 读 A 偏移 2048..3071B（超出 prefix TMA
  load 的 2048B box，A 窗口 8KB 内）、a20 写 C 偏移 2048..3071B（超出 suffix
  TMA store 的 C box 2048B）；结果不被输出，模板只做静态结构/窗口边界校验。
- **模板落地后状态**：kc-guard 已按本契约落 `multi_tma_pass_v1` 并登记 SHA 白名单
  `f339c713…3481`，preflight 0 errors；07:05 真机单次 FAIL，见 §4.2b。**此契约的
  “每段 pass 以 SYNC7+SYNC3 结束”正是与 stock 不变量的冲突点**，待修 v2 提案。
- **旧 guard findings（模板落地前）**：`TEMPLATE_BODY`（body idx19 a20 在表达式
  flush 前）、`TEMPLATE_OP`（body idx23 RAMP）、`TEMPLATE_SYNC`×3（idx16/20/21）；
  stock 前缀/后缀 policy 2 类走 `REVIEWED_P1_ELF_SHA256` 白名单（SHA
  `f339c713…3481`）。**TEMPLATE_* 不可 waiver**；模板落地后该 ELF 应 0 ERROR。
- **负例清单（已发 kc-guard，要求入 guard selftest）**：① 3 段 pass；② 缺
  sync7/sync3；③ a20 先于 a00 或同段双 a20；④ base=1536 或改 v9；⑤ arg/meta
  非 3 TMA+3u32；⑥ 改 prefix/suffix 1 word；⑦ body 注入未知 op（c00/d00/13）；
  ⑧ pass1 缺 base 加法或操作数未互换；⑨ 尾 pad 非 NOP；⑩ a00 T≠8 / a20 T≠0。
- **plan**：`pl1_desc_pack.xkg`（sha `88de6223…eb8c`）单 `buf t 4096 zero` + 3×
  `arg=tma:t:3:0/1/2:512,2,1:512,2,1,1:512,1,1,1` + `arg=u32:1069547520
  arg=u32:3196059648 arg=u32:0 block=512 dispatch=2 traversal=0 shared=0x20000`；
  待 kc-guard 落模板 + SHA 入册后 `xmnpu_preflight.py pl1_desc_pack.xkg
  --summary --allow-waiver --template-policy` 应 PASS（当前 7 errors = 2 stock
  policy + 5 TEMPLATE_*）。

### 4.4 `tma_loop_v1` 需求/语法草案（循环内 TMA；待 kc-asm 语义表）

> 状态：**草案**（2026-12-22 06:50，kc-elem）。目标是把 P2 的逐点多行/多 tile
> 从“编译期静态重复 pass”推进到“块内运行时计数循环 + TMA”；依赖 kc-asm 在
> `notes/xmnpu-p2-loop-semantics.md` 补 TMA-in-loop 的已验证语义（问题清单已发
> kc-asm m09440）。在模板/语义表落地前**不生成任何新 ELF、不触设备**。

**1) 已有证据与边界**
- P-M1-loop 真机 PASS（§4.2）：stock copyKernel 计数循环骨架在重建 ELF 中可
  运行（48w；word8 `d02/13` 读 u64@slot4→s250、word15 `d44/02` 早退、body
  `800/30` VMEM load + ALU + `820/30` VMEM store、word21–23 `d02/06` 指针流、
  word26 `d02/13 0xc004`、word27 `d4c/02` 回跳、word28 `d00/21` epilogue、word29
  `d40/01` EXIT），但**循环体内没有 TMA**、计数来自 VMEM 参数槽（非 TMA 描述符）。
- P-L1-pack（§4.3，待 `multi_tma_pass_v1` 模板）：TMA load/store 仍只在 prefix/
  suffix 各一次，body 是 2 段静态 pass（pass1 base=+1024B）。可用于**编译期
  固定 2 行/块**，不能运行时循环。
- 因此 `tma_loop_v1` 的未解点全部集中在：循环内 `a00/a20` 与描述符/坐标推进、
  窗口复用同步、计数/描述符 ABI 槽位、尾部/越界语义。

**2) 需 kc-asm 确认的语义（已发 m09440，按优先级）**
1. **骨架兼容**：copyKernel 型循环（`d02/13` + `d44/02` + `d4c/02` + `d00/21`）
   能否直接包 `a00`/`a20`（+`c00`）？请给 1–2 个最小 stock TMA-in-loop 内核的
   “循环头/体/尾” word 级注释（a00/a20/c00 相对回跳位置）。
2. **地址推进机制**：循环内每轮如何推进 GMEM 源/目的（重发 `c00/50`+`c00/20`
   改描述符？写 SMEM 坐标？a00/a20 的 T 字段/窗口偏移？每轮独立描述符？），
   以及允许的 descriptor slot 数/绑定顺序。
3. **同步配方**：a00 load→ALU、ALU/转换→a20 store、a20→下一轮 a00（窗口复用）
   或 epilogue store 的最小 SYNC 序列；是否需要 `sync(1,0,0,4)`、SYNC7、
   SYNC3 的新位置/组合（须由 stock 样本证明，不猜）。
4. **循环计数 ABI**：TMA 描述符已占 arg slot 0/2/4（3 描述符）与 u32 slot
   6/7/8（TileIR v1）；copyKernel 的 u64 计数在 slot4。**候选 ABI**：
   - 2 描述符 + u64 计数：descA=slot0、descC=slot2、u64 计数=slot4（`k_arg`
     slot 0/2/4 各 1 项；对照 copyKernel `000302030403`），in-place 时两描述符
     指向同一缓冲；需 kc-guard 新模板校验且验证 stock prefix 是否允许 2 描述符
     （现有 stock prefix 固定绑定 3 对 c00，可能需专用 prefix）；
   - 3 描述符 + 编译期计数：计数由 kc-asm/模板展开为固定次数（退化为静态多
     pass，不叫运行时循环）；
   - 3 描述符 + u64 计数需额外 ABI 槽（例如 slot 10/12 的 64-bit arg 映射），
     当前无证据，不先做。
   并确认 `d02/13` 读取的偏移与 arg 槽位映射、len 截断/早退行为（P-M1 仅验证
   len=8、block=128、traversal=1）。
5. **越界/predication**：循环体是否允许每轮 TMA box 截断（尾 tile 宽度用
   `box=Wt<W`，同 v1 已验证的 TMA box clip）？行尾/块尾是走计数早退（`len` =
   本节点实际行数）还是独立尾节点（lowering 将 rows 拆成 `q×rpb` + 尾行，与
   kc-ir 的固定 `rows_per_block` 策略一致）？v1.0 不做循环内 mask/predication。

**3) 语法草案（TileIR/TileGen 侧，供 kc-ir 对齐；以 stock 可证明为限）**
```
TileProgram(
  name, kind="tma_loop", dtype/compute,        # f32/f16/int 依 v1 组合
  loop = LoopSpec(count="arg_u64_slot4" | compile_time:int,
                  rows_per_block=rpb,           # 每块循环轮数（可运行时 len 给出）
                  advance_bytes=rpb_row_stride, # 每轮 a00/a20 地址增量（必须为
                  unroll=1),                    #   box 字节对齐且由 stock 样本证实）
  body = Expr,                                  # 行内逐元素表达式（a 读入，p 参数）
  tiling = {width W, box Wt<=512, stride, row_stride, in_place, sink},
  guard_template="tma_loop_v1",
)
```
- **保留 stock 固定骨架**：prefix（TMA load 首行/首块 + 描述符绑定）→ 计数
  初始化（`d02/13` u64@slot4→s250，若 ABI 采用）→ body（ALU/TMA 循环）→
  epilogue（sink store / `d00/21`/EXIT）。不自行发明 `d00`、`c00` 或新 SYNC
  组合；模板只接受 kc-asm 注释过的 word 序列（含允许的 reg/low 参数化）。
- **循环体内 sink store**：优先只做一次 epilogue TMA store（C 窗口保留最终 tile
  结果，与多 pass 相同）；若每轮必须写回，则明确要求 stock 证明 a20 的
  descriptor 重载/地址推进；累加型 sink 需固定 vreg 累加器与 epilogue 单次
  store，暂不列入首个探针。
- **多 tile 地址推进**：两种，先做前者：
  (a) 每轮 TMA `advance_bytes` 固定（一行或 `Wt` 的倍数）；
  (b) 列向多 tile：静态 base 加法（如 §4.3 pass1 +1024B）或循环 advance。
  列尾 `W % Wt != 0` 用最后一个节点 `Wt=W%Wt`（TMA 尾块截断）或尾节点单行，
  循环内不 predication。
- **定长小 rpb 的过渡方案**：在 `tma_loop_v1` 落地前，lowering 可继续用
  `multi_tma_pass_v1`（固定 1–2 pass）覆盖 2 行/块；>2 行/块的固定展开需扩展
  模板（window 8KB / box 2KB ⇒ f32 width=512 时最多 4 pass；窄 width 可更多），
  不建议在 lowering 里手写 TMA 偏移。

**4) 对 kc-ir 接口/IR 的需求反馈（`notes/xmnpu-p2-tileir-interface.md` / `tilegen.py`）**
- `TileProgram`/`LoopSpec` 需显式携带：`count`（运行时 arg 类型/槽位 vs
  编译期常数）、`rows_per_block`、`advance_bytes`（或 `tile_box_bytes` +
  `row_stride_bytes`）、`unroll`、`sink`（epilogue store vs per-iteration）、
  `guard_template`；canonical key 必须含 count 来源/值、advance、unroll、box/
  rpb 及 dtype 组合（否则不同循环会共用 ELF）。
- 行尾/列尾策略放 lowering 图侧（固定 `rows_per_block` + 尾节点；列尾用
  `box=Wt` 节点），后端不接收动态 shape、不做 mask；`interpret` 需按循环
  语义模拟 GMEM/TMA 推进与尾部保持，返回与 numpy 参考逐位一致的 buffer。
- `TileBackend.compile` 输出必须带 `template`（如 `multi_tma_pass_v1` /
  `tma_loop_v1`）与 `plan_args`（描述符/计数/参数槽位）供 guard 静态校验；
  模板/ELF 未通过 guard 时禁止进入 plan/真机（`diagnostics` 明确报缺模板）。
- 在 `tma_loop_v1` 未验证前，lowering 的环比只允许：单行节点、固定 2 行/块
  `multi_tma_pass_v1`、以及已知 v1 多 tile 节点；`--tile-backend` 默认关闭，
  避免生成未审模板的 ELF。

**5) 探针计划（等 kc-asm 语义表 + kc-guard 模板；每步单次真机、持锁/timeout/健康检查）**
- **P-L2a（最小 TMA-in-loop）**：2 描述符（A/C）+ u64 len=2（slot4）候选 ABI：
  循环 2 轮，每轮 a00 load 一行（box=Wt≤512）→ ALU（如 f32 x*p6+p7 或 x+1）→
  a20 store 一行（advance=stride*elem）；输出与 numpy 逐字节比较；若 ABI
  验证失败，停并回退离线分析（不改计数 ABI 盲试）。
- **P-L2b（多 tile 列推进）**：advance=box 字节或固定 base 加法，验证 W>512
  两行拼接（对照 `multi_tma_pass_v1` 的 P-L1 结果）。
- **P-L3（sink/累加）**：仅当 P-L2a/b 真机 PASS 且 stock 有每轮 store 证据。
- 每个探针先本地：构造→self_test/interpret→preflight `--template-policy`→
  新 SHA 入 guard 白名单→lead 窗口；证据/产物继续放 `artifacts/xmnpu/p2probes/`，
  不覆盖 P-M1 的 `device_pm1_*` 证据。

**6) 未决问题（阻塞项）**：stocks TMA-in-loop 样本/ABI 计数槽（kc-asm）、
模板结构（kc-guard）、loop IR 字段与 canonical key（kc-ir）、P-L1 模板落地
与真机窗口（kc-guard/lead）。

### 4.5 阶段 3b：P-L1-pack-v2（lead 07:45 批准，离线实现；未触设备）

- **设计（`multi_tma_pass_v2`）**：与 v1 唯一差异是 body 仅末段收尾：pass0
  （20 words，到 `a20` 即止，**不发射** `SYNC7/SYNC3`）+ pass1（26 words，末尾
  `a20[107]; SYNC7[108]; SYNC3[109]`），stock suffix `d4c/06` 紧接 word 110。
  其余（几何/描述符/args/meta/期望）与 v1 完全一致；仍离线，不触设备。
- **新产物**（`artifacts/xmnpu/p2probes/`；v1 证据 ELF/plan/input/expected/
  device_pl1* 字节保持不变，已 diff 校验）：
  - ELF `probe_ProbePackRowF32V2_1cf3a6338f.elf`：2624 B，text 160 words
    （逻辑 154 + 6 NOP pad），sha256 `1cf3a6338f01ae4824c781b3632e00ff2ca549844beacb40e93fb777674f992e`；
    kernel `ProbePackRowF32V2`，module `ProbePackRowF32V2.mida`，text_va 0x11180。
  - meta 与 v1 完全相同：abi `201000013026000018000000`、info
    `000000000000000007000000`、arg `000302030403060207020802`；presave 9w
    [0,9) = `_presave_words([6,7])`；prefix 55w [9,64)；body 46w [64,110)；
    suffix 44w [110,154)（首词 `d4c00f06...`）；NOP 6w [154,160)。
  - 词索引：pass0 a00[72]、a20[83]；pass1 a00[96]、a20[107]；sync7[108]、
    sync3[109]、suffix d4c/06[110]；c00=[23,24,45,46,116,117]；prefix 内
    sync7[62]/sync3[61]/d4c/06[63]（全 ELF sync7/sync3 各 2 个，body 内各 1 个）。
  - plan `pl1_desc_pack_v2.xkg` sha256
    `cdb80be06e3b1d8c69bfd9718e2cb77e5ced929ea5614ee075d8bc4effef9f2e`，文本同 v1
    仅换 ELF/kernel 名与 probe 注释：3×`arg=tma:t:3:0/1/2:512,2,1:512,2,1,1:512,1,1,1`
    + `arg=u32:1069547520 arg=u32:3196059648 arg=u32:0
    block=512 dispatch=2 traversal=0 shared=0x20000`。
  - input sha `e4a2e576b991b39dcfc242532f3ce487920daf9e0bf4d7559d8b111ca9932615`
    （同 v1 input 字节）；expected sha
    `5dd41c78...4dd8`（同 v1 expected 字节，因几何/公式/p6/p7 相同）。
- **C 窗口布局自洽检查（lead 要求 ①）**：box=512 f32=2048B=2 行（W=256；
  dispatch=2 块覆盖 4 行）。每块：
  - pass0 lane l∈[0,512) 读 A[l]，写 C[0,2048)，值 `f0(x[l])`（含 row0/row1 初值）；
  - pass1 lane l<256 读 A[256+l]（=row1 元素），写 C[1024+4l] → C[1024,2048)
    =`f1(row1)`；lane l≥256 读 A 越出 box（不入输出）、写 C[2048,3072) 越出
    C box（TMA store 不读，安全性属 §4.2b 同款 v1 行为）；
  - TMA store（box=2048B/块 × 2 块 = 4096B）输出每块 2 行：
    `[f0(row 2b), f1(row 2b+1)]`，全 4 行覆盖。
  - 本地窗口模型 `KP.simulate_pl1_pack_windows` 对拍：`out==ref_pl1_pack_f32`
    逐位一致；details：`box_bytes=2048, blocks=2, pass0_c_range=[0,2048],
    pass1_c_range=[1024,3072], pass1_store_visible=[1024,2048], store_bytes=4096`。
    另 v1 真机输出 4096B 全部写入且行位置正确（只是值为 pass0 的 f0），说明
    C 描述符 2 行/块 × dispatch=2 的 store 覆盖本身正常；v2 待验证的是 pass1
    执行/跨 pass 数据可见性。
- **本地验证（08:13）**：`tools/test_xmnpu_p2_probes.py` **136/136 PASS**（默认
  local-only，含 v2 构造/负例/窗口模型/模板/emit/dump/plan sha 锁定/device
  gate）；`xmnpu_p2_probes.py --selftest` 4 probes PASS；`--refcheck` 5 项 PASS
  （含 `pack_v2_ref`）；`--emit artifacts/xmnpu/p2probes` 生成 v2 产物且 v1
  证据字节不变；`--dump` v2 a00=[72,96]、a20=[83,107]、c00=[23,24,45,46,116,117]。
- **preflight**：08:14（kc-guard2 v2 契约落盘前）FAIL（预期）——
  `TEMPLATE_BODY: multi_tma_pass_v1 requires exactly 2 passes (48 body words at
  words 64..111); got 46 body words (suffix at idx 110)`。**08:23/08:27 复跑（guard
  08:18:41 已落 `multi_tma_pass_v2` + 冻结 v1）**：v2 plan+ELF **PASS**
  （`unwaived_errors=0 unwaived_warnings=0 waived=24`；plan errors=0 waived=12，
  ELF errors=0 warnings=12 waived=12）。v1 ELF/plan 按 fail-closed 规则
  `PLAN_PL1_DEVICE_FAILED`/`ELF_DEVICE_FAIL_RECORDED` 硬拒绝（保留证据、不会再上机）。
  注：manifest 与测试已同步 guard 落地状态（stage
  `stage-4b-pl1-v2-guard-approved-awaiting-device-window`；`PACK_V2_TEMPLATE.status`
  GUARD-APPROVED OFFLINE；本地测试 **136/136 PASS**，08:29）。
- **请求 kc-guard2（08:03 已发）**：落 `multi_tma_pass_v2` 契约（接受 46w body：
  仅末段尾 sync7+sync3 紧接 `d4c/06`；pass0 到 a20 止；base/交换/几何同 v1）、
  新 SHA 入册、负例；并请静态确认 `d4c/06` 语义。**kc-asm 08:17 初步结论**：
  `d4c/06` 全库 564 核/2522 marker，DemoAdd w54/w68 成对定界 body 区间；同一
  marker 区间内多个 a20 是 stock 合法形态（605/1958 段 ≥2 个 a20，某段 33 个），
  无需每个 a20 后 sync7/3；stock 尾 sync 顺序两种都有（sync7,sync3 1124 段、
  sync3,sync7 676 段）；v1 失败最可能是中段 sync7+sync3 破坏后续 pass 执行/流水，
  但多 TMA load/store 无中间 sync 的跨 pass 数据依赖尚未证明安全，v2 需真机
  单探针；若失败降级 per-pass 独立节点。
- **单次真机命令（待 lead 窗口；guard 已批准，不提前执行）**：将
  `probe_ProbePackRowF32V2_1cf3a6338f.elf`、`pl1_desc_pack_v2.xkg`、
  `pl1_desc_pack_v2.input.bin` 推至 `/data/local/tmp/fsr4_npu/p2probe_v2/`；持
  `/data/local/tmp/fsr4_npu/.devlock` flock + timeout 15s，经 `su -c` 运行
  `LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64
  timeout 15 /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run --plan
  pl1_desc_pack_v2.xkg --elf-dir /data/local/tmp/fsr4_npu/p2probe_v2 --in-file
  t:pl1_desc_pack_v2.input.bin --out-file t:out.bin`；pull `out.bin` 与
  expected 逐字节比较（expected sha `5dd41c78…4dd8`）；运前/后 health
  （state/root/boot_id/uptime）；若失败保留证据并停（回退每 pass 独立节点）。
  `--allow-device` 单次驱动草稿：`/tmp/kc_elem_work/p2_pl1_v2_run.py`（不访问
  设备除非显式 `--allow-device`；GOLD 校验 4 资产 sha、远程目录 `p2probe_v2`、
  输出存 `artifacts/xmnpu/p2probes/device_pl1_v2_out.bin`/`device_pl1_v2.log`）。

### 4.6 阶段 3c：每行独立单 pass 回退（lead 08:38 指示；离线完成 → 09:51/09:53 真机 PASS）
- **输入/期望**：与 P-L1-pack 完全相同（`pl1_desc_pack.input.bin` /
  `pl1_desc_pack.expected.bin`，4 行 × 256 f32，4096 B；expected sha
  `5dd41c78bd0b3d8750047faad8930964ab0a6ba6480002a67006c10c57f14dd8`）。行语义：
  `row 2k: y=(x*p6)+p7`，`row 2k+1: y=(x*p7)+p6`（p6=1.5/p7=-0.25）。
- **设计（不新造模板/指令；全部复用已验证单 pass TileIR v1）**：
  - 每行 1 个 `tile_pointwise` v1 节点：`rows=1, width=256, f32→f32`，3 TMA
    描述符（fmt=3，gid 0/1/2；P1=256,1,1；P2=256,1,1,1；P3=256,1,1,1）+
    `block=512 dispatch=1 traversal=0 shared=0x20000`；无中段 sync，无多 pass；
  - 共享父缓冲 `x`/`y`（4096 B zero init）与行别名 `subbuf x__r{r} x r*1024 1024`、
    `subbuf y__r{r} y r*1024 1024`（r=1..3；r=0 直接用父缓冲名）；节点按
    `edge row0 row1 → row1 row2 → row2 row3` 串行（保证无并行写冲突）；
  - **scalar 模式**：单 ELF/kernel `row_affine_f32_w256.elf`（sha
    `d356818794d4d176921dab6b953a794fae00ea3f86348543040986c5e927114c`，2480 B；
    kernel text 72 words/1152 B；kernel `tile_7c787be4d3`，params [6,7]）。每行
    node 用运行时 u32 槽 6/7 传
    p6/p7：偶数行 `arg=u32:1069547520 arg=u32:3196059648`，奇数行互换
    `3196059648/1069547520`，槽 8=0；4 节点共享同一 ELF；
  - **rowparam 模式**：单 ELF/kernel `row_param_affine_f32_w256.elf`（sha
    `c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9`，2352 B；
    kernel text 64 words/1024 B；kernel `tile_7148b066d6`，expr
    `a*rowparam(0)+rowparam(1)`，kW=2）；
    父 P 缓冲 32 B = 4 行 × [p6,p7]/[p7,p6]，每行 `subbuf p__r{r} p r*8 8`
    作 desc1（fmt=3、gid=1、P1=2,1,1）；每行 u32 槽 6/7/8 全 0；
  - plan：`pl1_row_scalar.xkg` sha `7aaf2bc9bf69d70cc9743ac32821b6d56a29e2ed04844cadd36aa856b812379d`；
    `pl1_row_param.xkg` sha `f853111947ca9d935269d43f34661306d947420d4463187e322aa488092c6f95`；
    `pl1_row_param.p.bin` sha `f2341617b871af07b5e9529a60b449a7adfc1a3c11271145359c6aed16cafd5e`。
- **离线验证（09:05–09:09）**：
  - `tools/xmnpu_p2_rowfallback.py --selftest`：scalar/rowparam 均
    `expected_match: true`（逐行 `TO.node_ref`（TileIR v1 interpret）组装输出
    == `pack_io` expected 字节）；
  - `tools/test_xmnpu_p2_probes.py` **146/146 PASS**（新增 manifest
    `row_fallback` 摘要/两 ELF+plan+p SHA 锁定/plan 文本 subbuf+多 node+edges/
    interpret 对拍/emit 幂等；`--device` 仍拒绝）；
  - `xmnpu_p2_probes.py --selftest/--refcheck` PASS；`--emit artifacts/xmnpu/p2probes`
    保留 v1/v2 证据字节不变；QA `run_local_tests.py` **26/26 PASS**；
  - **preflight（`--allow-waiver --template-policy --summary`，输出存
    `artifacts/xmnpu/p2probes/row_fallback_preflight.txt`）**：
    - scalar plan+ELF **PASS**（`unwaived_errors=0`；plan waived=11、ELF
      waived=11，stock 固定位 `ISA_SYNC/ISA_CTRL` 按 `tileir_pointwise_v1` 结构
      契约 waiver）；
    - rowparam plan+ELF **FAIL**（`unwaived_errors=5`：`TEMPLATE_BODY` ×1
      「uses_a=True/uses_b=False disagrees with load T set [8, 9]」 + 同一 ELF 的
      stock 位 `ISA_SYNC_UNVERIFIED`×22 `ISA_CTRL_UNVERIFIED`×4；无高等级运行
      hazard）。原因：guard `tileir_pointwise_v1` 未识别 rowparam 的 T=9 参数
      载入（无 `uses_b` 但表达式含 `a00 T=9` 载 param 缓冲）；需 kc-guard2 小
      扩展模板（T 集合允许 {8,9} 当表达式为 rowparam 形态）并将两新 ELF/plan
      复核入册（device NOT RUN）。
  - 两模式均**未触设备**；单次真机命令草案（待 kc-guard2 与 lead 放行）：
    push `pl1_row_scalar.xkg` + `row_affine_f32_w256.elf`（或 rowparam 三文件）
    与 `pl1_desc_pack.input.bin` 至 `/data/local/tmp/fsr4_npu/p2probe_rf/`；持
    `.devlock` + timeout 15s 运行 `xmnpu_kgraph_run --plan pl1_row_scalar.xkg
    --elf-dir … --in-file x:pl1_desc_pack.input.bin --out-file y:out.bin`
    （rowparam 另 `--in-file p:pl1_row_param.p.bin`）；pull 后与 expected
    逐字节比较；失败即停并保留证据，不重试。
  - **09:51/09:53 真机结果（lead 09:52 窗口批准；两组合串行、各严格单次、无重试）**：
    1. scalar：`pl1_row_scalar.xkg`（sha `7aaf2bc9…379d`）+ `row_affine_f32_w256.elf`
       （sha `d3568187…114c`）→ `GetFunction=tile_7c787be4d3`、
       `Instantiate=0 (0.788 ms)`、`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (1.089 ms)`；
       out 4096 B sha `5dd41c78bd0b3d8750047faad8930964ab0a6ba6480002a67006c10c57f14dd8`
       **1024/1024 f32 匹配 expected**；健康 before/after `boot_id=26dedf3e…01a` 不变、
       root uid=0、无重启；证据 `device_rf_scalar_out.bin`/`device_rf_scalar.log`
       （log sha `e6864572…b540`）。
    2. rowparam：`pl1_row_param.xkg`（sha `f8531119…c6f95`）+ `row_param_affine_f32_w256.elf`
       （sha `c25b43fb…cac9`）+ `p.bin`（sha `f2341617…fd5e`）→
       `GetFunction=tile_7148b066d6`、`Instantiate=0 (0.681 ms)`、
       `LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (1.248 ms)`；out sha `5dd41c78…4dd8`
       **1024/1024 匹配**；健康 before/after `boot_id=26dedf3e…01a` 不变、root uid=0；
       证据 `device_rf_rowparam_out.bin`/`device_rf_rowparam.log`（log sha `13c1f8f5…fd303`）。
    3. preflight（`--allow-waiver --template-policy --summary`，四文件同跑）：
       `targets=4 (plans=2 elfs=2) unwaived_errors=0 unwaived_warnings=0 waived=48 missing=0`
       （scalar plan waived=11、rowparam plan waived=13 及各自 ELF 11/13；已刷新
       `row_fallback_preflight.txt`）。guard2 入册：scalar 命中既有 `tileir_pointwise_v1`
       精确 SHA；rowparam 命中新契约 `tileir_pointwise_v1_rowparam`（仅精确 SHA
       `c25b43fb…cac9` + 当前 rowparam 发射形态，见 notes/xmnpu-guard.md §9.32）。
    4. 结论：**row-fallback（每行独立单 pass v1/rowparam 节点 + subbuf 别名 + 串行边）
       真机两组合均 bit-exact PASS**；完整设计/GC 集成最小 hunk 建议见
       `notes/xmnpu-p2-rowfallback.md`。

## 5. 仍待 kc-asm/kc-guard 澄清
1. `d00/13/d00/20/d00/21` 内部语义与计数初值（原型已真机确认可跑：out[i]=i+1、
   len=8 截断正确，见 §4.2；但 d00 精确字段语义仍未解，新模板不得自造 d00）。
2. `c00/20` 的 reg 字段含义、描述符绑定与窗口顺序（现用 stock 固定 prefix/suffix
   绑定，不自定义绑定）。
3. TMA 行坐标与 P1[0] stride 的关系（P-L1-pack 依赖 block b 起点 = b*512；既有
   v1/v2 宽行测试已真机验证过 stride/dispatch，但 in-place 同缓冲 3 描述符
   load→store 组合在 P-L1 中已运行，但被 pass0 提前收敛遮住，v2 才真正验证）。
4. **（07:05 新发现，阻塞多 pass）** `sync7`/`sync3` 与 `d4c/06` 的精确语义与
   配对规则：stock 686 核中 2521/2521 个 `sync7` 后紧跟 `d4c/06`（或 `sync3`
   →`d4c/06`），且多段内核只在最终段尾放一次 `sync7+sync3` 后接 suffix
   `d4c/06`；本探针 pass0 的 `sync7+sync3` 后接 pass1 代码导致 pass1 不生效
   （out=`f0(x)`）。需 kc-guard 确认 `multi_tma_pass_v2` 模板（非末段到 `a20`
   即止，禁止 sync7/sync3；末段 `a20; sync7; sync3` 紧接 suffix `d4c/06`）；
   kc-asm 08:17 初步：`d4c/06` 全库 564 核/2522 marker，DemoAdd w54/w68 成对
   定界 body；同段多 a20 合法（605/1958 段 ≥2 个，max 33），无需每 a20 后
   sync；v1 失败最可能是中段 sync7+sync3 破坏后续 pass 执行/流水；但多 TMA
   load/store 无中间 sync 的跨 pass 数据依赖尚未证明安全，v2 需真机单探针。
5. 多 pass body 内同窗口 C 保留与越界元素安全性（待 v2 真机验证；pass1 的 a00
   偏移 +1024B 超出 A 的 2048B box、a20 偏移写入 C box 外，结果不入输出）。
6. **（08:32 v2 FAIL 后更新）** 单核多 pass（v1/v2）均 FAIL 且输出逐字节相同
   （row1/row3=f0）：`d4c/06` 紧接 suffix 仍无法让 pass1 生效，“中段 sync 违规”
   不再是充分解释；pass 级执行/退出语义仍待 kc-asm/kc-guard 静态确认。**当前
   多 pass 路线停用**，改用每行独立单 pass 节点（§4.6）。
7. **（本机 preflight 发现，待 kc-guard2）** `tileir_pointwise_v1` 模板不识别
   TileIR v1 rowparam 内核：表达式 `a00 T=9`（参数缓冲 desc1）在 uses_b=False
   时触发 `TEMPLATE_BODY ... load T set [8, 9]`。可行方向：模板在 offset setup
   uses_a=True/uses_b=False 且 T 集合为 {8,9} 时识别 param 载入（要求 T=9 仅出现
   于 movi_v(9,0x2000+4k)+a00 T=9 reg=3+sync4 的 rowparam 序列）；或按已评审
   ELF 入册豁免（device NOT RUN）。scalar 模式无此问题。
   **（09:51 更新）** kc-guard2 已落独立契约 `tileir_pointwise_v1_rowparam`（仅精确
   SHA `c25b43fb…cac9` + 当前发射形态；普通 `tileir_pointwise_v1` 不放松），
   scalar ELF 入册既有 `tileir_pointwise_v1` 精确 SHA；两组合 preflight PASS
   （unwaived=0；`targets=4 waived=48`），均已在 09:51/09:53 真机单次 PASS（§4.6）。

## 6. 阶段计划与放行条件

- **阶段 1（已完成，本地）**：P-M1-loop / P-L1-pack 构造器 + 参考 + 确定性 IO +
  plan + manifest + 本地测试（74/74）+ preflight + 笔记/消息。
- **阶段 2（阻塞：lead 窗口 + kc-guard 复核/白名单）**：
  1. **P-M1-loop 真机最小验证（1 次）— 06:20 已完成 PASS（§4.2）**：
     push ELF + plan，持 `.devlock`、timeout（建议
     15–20s），`xmnpu_kgraph_run --plan pm1_alu_loop.xkg --elf-dir <dir> --out-file
     out:...`；比对 out 前 8 个 f32 = 1..8、其余 0；统计耗时/同步标志
     `StreamSync=0 DeviceSync=0`。设备路径建议 `/data/local/tmp/fsr4_npu/p2probe`。
  2. P-L1-pack 真机（**kc-guard 当前拒绝；需等 `multi_tma_pass_v1` 模板落地 + 新 SHA
     入册后再等 lead 窗口**）：push input/plan/ELF，`--in-file t:input.bin
     --out-file t:out.bin`；与 `expected.bin` 逐字节比较；若失败保留输出，离线分析
     （不回退真机试错）。
  3. 阶段 2 真机 harness 不入生产库（P-M1 已用 `/tmp/kc_elem_work/p2_stage2.py`
     单次执行并留存证据）；`--device` 默认拒绝（不访问 adb/设备）。
- **阶段 3（P-L1 真机 FAIL 07:05；待 lead/kc-guard 决定 v2 模板）**：
  1. 精确结构/负例已发 kc-guard（06:31）并写入 §4.3 + 代码常量 `PACK_TEMPLATE`；
     kc-guard 随后落 `multi_tma_pass_v1` 模板 + SHA 白名单；
  2. `tools/test_xmnpu_p2_probes.py` 默认 local-only **94/94**（含阶段 2/3 元数据、
     P-L1 FAIL 记录/证据断言、plan sha 锁定、device gate 拒绝）；
  3. **P-L1-pack 已真机单次运行 FAIL（§4.2b）**：out=`f0(x)` 全 4 行，pass1 未生效；
     根因证据=pass0 的 `sync7/sync3` 后接 pass1（违反 stock 2521/2521 配对不变量）；
     已回报 lead/kc-guard，**暂停新 ELF 生成与设备动作，等指示**；
  4. **阶段 3b（v2 离线已实现 08:13，待 kc-guard2 契约 + 白名单 + lead 窗口）**：
     `ProbePackRowF32V2`（sha `1cf3a633…f992e`）+ plan `pl1_desc_pack_v2.xkg`
     （sha `cdb80be0…f2e`）已 emit；本地测试 **136/136**、窗口模型对拍、v1
     证据字节校验通过；preflight 当前仍因 `multi_tma_pass_v1` 期待 48w body 报
     `TEMPLATE_BODY`，待 kc-guard2 落 `multi_tma_pass_v2` 后应 PASS；
  5. 下一步（需 lead 窗口）：push v2 三文件 → 持锁/timeout 单次真机 →
     对比 expected sha `5dd41c78…4dd8`；失败则停并回退每 pass 独立节点；
     之后设计 `tma_loop_v1`（需 kc-asm 语义表）与 kc-ir lowering 接入；
  6. 若 v2 仍失败：停止真机试错，回退到已验证的单 pass/单行节点方案（kc-ir
     lowering 多节点/子缓冲别名），多 pass 作为待 kc-asm 语义表研究项。
- **阶段 3b 真机结果（08:32，单次）**：`multi_tma_pass_v2` **FAIL**；输出 4096 B
  sha `e5c991decbfb17202dec7e0d7cf4e2a8c6d325b68c0b9c48f3ec69b5db847ec4`
  与 v1 输出逐字节相同（row1/row3 仍为 `f0`，两文件 sha 均为
  `e5c991dedeb012f395a674abce1fd015ffb183e5ce547fc69317ed832547847e`）；
  `StreamSync=0 DeviceSync=0`，`instantiate 0.305 ms / launch 1.038 ms`，
  前后健康正常（boot_id 不变、root 在）；
  kc-guard2 已将 v1/v2 冻结 fail-closed（`PLAN_PL1_DEVICE_FAILED` /
  `ELF_DEVICE_FAIL_RECORDED` / 新增 v2 记录）。证据：`artifacts/xmnpu/p2probes/
  device_pl1_v2_out.bin` / `device_pl1_v2.log`。
- **阶段 3c（08:38 lead 指示 → 离线完成，device NOT RUN）**：
  1. 已实现 `tools/xmnpu_p2_rowfallback.py`（scalar / rowparam 两模式，每行独立
     单 pass `tile_pointwise` v1 节点 + 行 `subbuf` 别名 + serial edges），见 §4.6；
     两模式 `interpret` 与 expected 逐字节一致，生成 2 新 ELF + 2 新 plan +
     `pl1_row_param.p.bin`；本地测试 **146/146 PASS**、QA **26/26 PASS**；
  2. `xmnpu_preflight --allow-waiver --template-policy --summary`：初版 scalar
     plan+ELF PASS（stock 固定位 waived=11+11）、rowparam FAIL（`TEMPLATE_BODY`
     `[8, 9]`）→ 已请 kc-guard2 复核；**09:51 guard2 落 `tileir_pointwise_v1_rowparam`
     新契约 + 两 ELF 入册后四文件 PASS（unwaived=0，waived=48；`row_fallback_preflight.txt`
     已刷新）**；
  3. **09:51/09:53 真机两组合串行单次 PASS（§4.6 详证）**：scalar、rowparam 均
     1024/1024 bit-exact，DeviceSync=0，前后健康（boot_id 不变、root uid=0）。
     本方案即逐行独立节点，无多 pass/中段 sync；失败回退条款未触发。
- 当前 `--device` 行为：`--device`/CLI 立即报错 `BLOCKED`，不访问 adb/设备。

## 7. 协调记录与历史

- 2026-12-22 04:00 阶段 0：给 kc-asm/kc-guard/lead 发消息；kc-asm 随后落
  `notes/xmnpu-p2-loop-semantics.md`（understood copyKernel 计数循环骨架 + 5 问）；
  lead 指示 P-M1 用计数循环原型、P-L1 降级到 box≤512。
- 2026-12-22 05:10–05:50 阶段 1：重建原型（sha 逐字节一致）、P-L1-pack box=512
  两段 pass、拆出 `xmnpu_p2_probes.py`、本地测试 74/74、preflight、笔记；已向
  lead/kc-ir/kc-guard 同步。
- 2026-12-22 05:45 按 lead/kc-ir 要求把默认触设备的测试改为默认 local-only
  （显式 `--device`/`--device-only` 才上真机）：`test_xmnpu_tileir_reduce.py`、
  `test_xmnpu_tileir_ops.py`、`test_xmnpu_elem_graph.py`（`--device` 为 `--verify`
  别名）；实跑默认均仅本地且 PASS（15/51/7）。`test_xmnpu_tileir.py` 本已默认本地、
  `test_xmnpu_elem.py` 需 `--verify`/`--local-only`。
- 2026-12-22 06:14 kc-guard 复核：P-M1-loop APPROVED（入册 `REVIEWED_P1_ELF_SHA256`，
  probe-only、device NOT RUN；范围限当前 plan len=8/block=128/dispatch=1/traversal=1）；
  P-L1-pack 拒绝入册，须先落 `multi_tma_pass_v1` 模板（下一窗口）。阶段 2 harness
  草稿在 `/tmp/kc_elem_work/p2_stage2.py`（`--allow-device` 显式门禁；未入库）。
- 2026-12-22 06:20 **P-M1-loop 真机单次 PASS**（lead 窗口 06:19 放行；`.devlock`
  + timeout 15s；StreamSync=0/DeviceSync=0，1.206 ms；out 4096B 与 expected 逐字节
  一致，前 8 f32=1..8，其余 0；前后健康正常 boot_id 不变 root 在；证据
  `artifacts/xmnpu/p2probes/device_pm1_out.bin`、`device_pm1.log`）。已回报 lead 与
  kc-guard；P-L1 等模板；窗口结束后工具保持未改（仅 notes/artifacts）。
- 2026-12-22 06:27 lead 窗口结束；指示把 P-L1 精确结构/测试要求发 kc-guard，并先
  备好 task-75 阶段 2/3 本地材料（测试回归默认 local-only）。
- 2026-12-22 06:31 向 kc-guard 发 `multi_tma_pass_v1` 精确结构/规则/正负例清单
  （m09356）；06:34–06:38 更新 `xmnpu_p2_probes.py`（`PM1_DEVICE_RESULT`、
  `PACK_TEMPLATE`、`stage_status()`、`--status`、manifest device_results）与
  `test_xmnpu_p2_probes.py`（88/88 PASS，默认 local-only），重生成 manifest（plan
  sha 保持 `4aa73f93…a877`/`88de6223…eb8c` 未变）；preflight：pm1 PASS、pl1 仍
  7 errors 待模板。证据文件 `device_pm1_out.bin`/`device_pm1.log` 保留。
- 2026-12-22 07:05 **P-L1-pack 真机单次 FAIL**（kc-guard `multi_tma_pass_v1` 落盘+白
  名单后，lead 放行）：out 4096B sha `e5c991de…47e`，4 行全为 pass0 `f0(x)`，
  pass1 未生效；同步/耗时正常（`StreamSync=0 DeviceSync=0`，1.042 ms），前后健康
  正常；证据 `device_pl1_out.bin`/`device_pl1.log`。
- 2026-12-22 07:07–07:40 离线根因：stock 686 核扫描（`sync7` 100% 后接
  `d4c/06` 或 `sync3→d4c/06` 2521/2521；多段内核仅末段一次 sync7+sync3 后接
  suffix `d4c/06`）；提案 `multi_tma_pass_v2`。已更新
  `xmnpu_p2_probes.py`（`PACK_DEVICE_RESULT`、manifest/stage_status/device_stub）、
  `test_xmnpu_p2_probes.py`（94/94 PASS；含 `device_pl1_out.bin`==`f0(x)` 全 1024
  元素断言与 log sha）、manifest（不改 ELF/plan 字节：两 ELF 与两 plan sha 校验
  `OK`）；笔记 §4.2b/§5/§6。待 lead/kc-guard 指示后才生成 v2 ELF。
- 写范围：仅 `tools/xmnpu_kernels_p2probe.py`、`tools/xmnpu_p2_probes.py`、
  `tools/test_xmnpu_p2_probes.py`、`tools/test_xmnpu_tileir_{ops,reduce}.py`、
  `tools/test_xmnpu_elem_graph.py`（仅默认开关）、`notes/xmnpu-p2-probes.md`、
  `artifacts/xmnpu/p2probes/`。未改共享工具（tileir/graph_compiler/guard 等）。
- 2026-12-22 07:45 lead 批准离线实现 `multi_tma_pass_v2`（不触设备；新目录/文件名，
  不覆盖 v1 证据）并检查 C 描述符布局/expected 对齐/guard 契约+新 SHA+负例/
  d4c/06 静态确认；08:03 已请 kc-guard/kc-asm 确认 `d4c/06` 并报 v2 ELF sha
  `1cf3a633…`；kc-guard 07:58 换班为 kc-guard2（v1 ELF 冻结硬拒绝；实现 v2 契约）。
- 2026-12-22 07:54–08:13 实现 v2：`xmnpu_kernels_p2probe.py`（`_pass_body
  emit_tail_sync`、`simulate_pl1_pack_windows`、`build_pl1_desc_pack_v2_f32`、
  `_write_if_changed`）、`xmnpu_p2_probes.py`（`PACK_V2_*` 常量/模板/emit/manifest/
  stage_status/refcheck/device_stub）、`test_xmnpu_p2_probes.py`（136/136 PASS）；
  emit 后 v1 ELF/plan/input/expected/device 证据 sha 全部不变；dump 校验 v2
  a00/a20/c00/sync7/sync3/suffix 位置；preflight 08:14 仍报 TEMPLATE_BODY（待契约）；
  kc-asm 08:17 回复 d4c/06 初步分析（§4.5/§5）。
- 2026-12-22 08:18 kc-guard2 落 `multi_tma_pass_v2` 契约 + 新 SHA 入册，v1 冻结；
  08:23/08:27 preflight v2 PASS；08:32 lead 放行窗口内 v2 **真机单次 FAIL**
  （输出与 v1 逐字节相同）；随后 kc-guard2 更新 fail-closed 清单；证据存档
  `device_pl1_v2_out.bin`/`device_pl1_v2.log`。
- 2026-12-22 08:38 lead 决定：单核多 pass 路线停用（失败即停，不再真机试错），
  回退“每行独立单 pass 节点”（scalar / rowparam 两模式；x/y 行 subbuf 别名），
  要求离线实现 + interpret/expected 对拍 + preflight 输出 + 单次真机命令，待
  lead 放行（放行前不动设备）；若仍失败立即停。
- 2026-12-22 08:45–09:18 实现 `tools/xmnpu_p2_rowfallback.py`；`xmnpu_p2_probes.py`
  接入（`ROW_SCALAR`/`ROW_PARAM` 常量、`build_row_fallback_plans`、
  `row_fallback_devices()`、manifest `row_fallback` 摘要、`stage_status`
  stage-4d、`--dump`/`--emit`/`--selftest`）；`test_xmnpu_p2_probes.py` 扩展至
  **146/146 PASS**；emit 产物 2 新 ELF + 2 新 plan + `pl1_row_param.p.bin`；
  `row_fallback_preflight.txt` 存档；笔记 §0/§4.6/§5/§6/§7 更新。
- 2026-12-22 09:21 回复 kc-asm task-79（int8/u8 内核清单、qconv depthwise 现状、
  plan 展开接口说明）；待发：lead（3c 证据/结果/单次命令）、kc-guard2（rowparam
  `tileir_pointwise_v1` 模板扩展 + 两新 ELF/plan 入册请求）。
- 2026-12-22 09:29 向 lead/kc-guard2 发 3c 离线复核请求（rowparam `T=9` 模板扩展 +
  两 ELF/plan 入册；gated 设备探针请求）；09:51 kc-guard2 回复：scalar 命中既有
  `tileir_pointwise_v1` 精确 SHA、rowparam 新契约 `tileir_pointwise_v1_rowparam`
  （仅精确 SHA `c25b43fb…cac9`）、两组合 preflight PASS（unwaived=0）、guard 126/126
  + preflight 35/35 + QA 26/26 PASS；09:52 lead 批准真机窗口（scalar→rowparam 串行
  各单次、持锁+timeout 15s、健康检查、失败即停不重试）。
- 2026-12-22 09:51/09:53 **真机两组合 PASS**：scalar（Instantiate 0.788 ms / launch
  1.089 ms、out sha `5dd41c78…dd8`、1024/1024 bit-exact）→ rowparam（Instantiate
  0.681 ms / launch 1.248 ms、out sha `5dd41c78…dd8`、1024/1024 bit-exact）；
  health before/after boot_id `26dedf3e…01a` 不变、root uid=0；adbs 0.12/0.13 s。
  证据 `artifacts/xmnpu/p2probes/device_rf_scalar*`、`device_rf_rowparam*`；
  `row_fallback_preflight.txt` 刷新（targets=4 waived=48 unwaived=0）。
- 2026-12-22 09:54 向 lead/kc-model/kc-ir 同步真机 PASS 证据与精确 SHA 绑定；
  09:56 落盘 `notes/xmnpu-p2-rowfallback.md`（真机证据 + 结构 + GC 集成最小 hunk
  设计 + kc-ir TileBackend 多行后端接口 + 限制）；更新本笔记 §4.6/§5/§6/§7 与
  `artifacts/xmnpu/p2probes/manifest.json` 的 `row_fallback`/`device_results`。
- 2026-12-22 09:55 kc-ir 对齐：多行后端可走 `TileBackend` + per-row 节点 + 别名，
  默认 `tile_backend=None` 逐字节不变；待我 row-fallback note 落盘后按最小 hunk
  建议集成（当前我只出设计与文档，未改共享 GC/tileir）。
