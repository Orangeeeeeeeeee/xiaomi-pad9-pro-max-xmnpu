# xmnpu P2 探针笔记（task-75：ABI 槽位 / 静态多描述符 / ALU 计数循环）

> 状态：**阶段 1 本地闭环完成（05:50）+ 阶段 2 P-M1-loop 真机 PASS（06:20）**
> （2026-12-22，kc-elem）。P-M1-loop 在 lead 窗口内经 kc-guard APPROVED/入册后单次
> 真机运行成功，与 numpy 参考**逐字节一致**（§4.2）；**P-L1-pack 未触设备**
> （kc-guard 当前拒绝入册，等 `multi_tma_pass_v1` 模板 + 下一窗口）。阶段 0 的三个草稿（展开参考 `ProbeAluRepeatN3`、box=768
> 的 `ProbePackRowF32`、4 描述符 `ProbeTwoRowF32`）已从产物与脚本中撤除（见 §7
> 历史）；当前只有两个具名探针：**P-M1-loop**（`aluLoopProbe`）与 **P-L1-pack**
> （`ProbePackRowF32`，box≤512 降级版）。
> 相关：`notes/xmnpu-p2-loop-research.md`（调研/方案）、
> `notes/xmnpu-p2-loop-semantics.md`（kc-asm 循环语义与 prototype）、
> `notes/xmnpu-p2-tileir-interface.md`（kc-ir 接口稿，已评审 §8）。
> 产物：`tools/xmnpu_kernels_p2probe.py`、`tools/xmnpu_p2_probes.py`、
> `tools/test_xmnpu_p2_probes.py`、`artifacts/xmnpu/p2probes/`（2 ELF + 2 plan +
> expected/input + manifest，可重生成）。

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
3. **本地检查 74/74 PASS**：`tools/test_xmnpu_p2_probes.py`（默认仅本地；`--device`
   返回 2 且不访问 adb）；`xmnpu_p2_probes.py --selftest/--refcheck/--emit/--dump`
   全 PASS；`--emit` 幂等并清理阶段 0 遗留文件。
4. **真机动作（仅 P-M1-loop，单次）**：06:20 在 lead 放行窗口内执行 1 次，持
   `.devlock`、timeout 15s、launch 按批准范围（len=8/block=128,1,1/dispatch=1,1,1/
   traversal=1），PASS；前后健康检查均正常（无重启、root 在）。`--device` 默认仍
   拒绝（阶段 1 门禁保留；阶段 2 harness 草稿 `/tmp/kc_elem_work/p2_stage2.py`
   需 `--allow-device` 显式开关，未入库）。P-L1-pack 真机未跑。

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
- 已向 kc-guard 提供 `multi_tma_pass_v1` 结构事实：ELF meta
  `abi=201000013026000018000000`、`info=...07000000`、`arg=000302030403060207020802`
  （TileIR v1 标准 3 TMA + 3 u32）；text = `_presave_words([6,7])` 9w + stock prefix
  55w + body 2×24w（`tools/xmnpu_kernels_p2probe.py:_pass_body`）+ stock suffix
  44w + 4w 128B 对齐填充 = 160w；word 64..111 为两段 pass 的全部指令。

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

## 5. 仍待 kc-asm/kc-guard 澄清（不阻塞 P-M1-loop）
1. `d00/13/d00/20/d00/21` 内部语义与计数初值（原型已真机确认可跑：out[i]=i+1、
   len=8 截断正确，见 §4.2；但 d00 精确字段语义仍未解，新模板不得自造 d00）。
2. `c00/20` 的 reg 字段含义、描述符绑定与窗口顺序（现用 stock 固定 prefix/suffix
   绑定，不自定义绑定）。
3. TMA 行坐标与 P1[0] stride 的关系（P-L1-pack 依赖 block b 起点 = b*512；既有
   v1/v2 宽行测试已真机验证过 stride/dispatch，但 in-place 同缓冲 3 描述符
   load→store 组合未验证）。
4. 多 pass body 内同窗口 C 保留与越界元素安全性（P-L1-pack 探针核心验证点）。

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
  3. 阶段 2 harness 尚未实现（`--device` 仍拒绝；`tests/test_xmnpu_p2_probes.py
     --device` 返回 2）。实现时沿用 `test_xmnpu_tileir_ops.py` 的 adb/flock/
     timeout 模板，默认仅本地、`--device` 显式才上真机。
- 当前 `--device` 行为：直接报错退出，不访问 adb/设备。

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
- 写范围：仅 `tools/xmnpu_kernels_p2probe.py`、`tools/xmnpu_p2_probes.py`、
  `tools/test_xmnpu_p2_probes.py`、`tools/test_xmnpu_tileir_{ops,reduce}.py`、
  `tools/test_xmnpu_elem_graph.py`（仅默认开关）、`notes/xmnpu-p2-probes.md`、
  `artifacts/xmnpu/p2probes/`。未改共享工具（tileir/graph_compiler/guard 等）。
