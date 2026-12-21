# xmnpu stock `convSplitHW` 几何安全矩阵（task-54 协查 / task-59 守卫输入）

> 状态：**进行中（真机单节点实验数据）** · 最后更新 2026-12-21 20:15（kc-ir）
> 真机约束：`.devlock` + `timeout 15`，单节点单次，整数（±1）输入/权重，每批 ≤30 例，不跑整图；
> 全部用例先本地 `xmnpu_graph_compiler.interpret` 对拍 numpy 精确值（f16 整数和，无舍入）。
> 产物：`/tmp/conv_probe/batch_<A1|A2|A3|B1|B2|C1|C2|D1|D2|E>.json`、`cases/<name>/`、`batch_*.log`、
> 复现脚本 `/tmp/conv_probe/batch.py`（`python /tmp/conv_probe/batch.py <batch_name>`）。
> 设备健康：adbd 正常、无重启、无 timeout、无 rc≠0；最后设备操作 20:08（batch E，20 例）。

## 1. 触发场景

resnet18_v2 / squeezenet11 / mobilenetv2 真机结果与 local interpret 不一致（超 f16 容差），
最小化定位到 **stock `convSplitHW` kernel（`convSplitHW.elf`，非 convgen/非 bias/非 BN）**：
单节点 f16 整数输入，在部分几何下设备输出大错（值远超单 conv 理论界），相同几何本地 interpret 与
numpy 参考逐位一致。`O=64` 的 16 通道 tile 坏，其他 OC 块完好；随后所有下游被污染（resnet 层错误率
由块 0→3 递减 62/35/10/0%；super_resolution 行带 9 行周期；squeezenet11 整网 NaN）。

## 2. 几何参数与实验约定

`convSplitHW` 单节点调用（GC `conv_node_params` + `CO.conv_node_params` 同值）：
`p5=Hp*C*align16(Wp)*2`，`p6=OH*align512(OW*OC*2)`，`p7=OC*K'*2`（f16，`K'=16*KH*KW*ceil(C/16)?`
按 conv-raw §6 `K'`；实验实际用 `conv_node_params` 生成），`p8=OH,p9=OW,Hp=H+2pad,Wp=W+2pad`，
要求 `p5+p6+p7 < 0x80000 (524288)`（smem 上限，conv-general/raw 既有结论；batch 内置断言）。
输入 NHWC f16 物理 `Wp` 宽（右侧补 pad）；输出物理 `OW*OC` 行宽按 512B 对齐。
`make_case(name,H,W,C,OC,K,pad,seed,Wpad_to=None)`：逻辑输入 `[H,W,C]`，可选右零 pad 到
`Wpad_to`（物理宽度），期望=逻辑 f16 conv，并校验物理输出 `[:, :OW_log]` 与逻辑期望逐位一致（`slice_exact`）。
限定：`C%16==0`、`OC` 合法、`KH=KW=K` 方核、`stride=1,dilation=1,group=1`、对称 `pad`。

## 3. 结果矩阵（全量 batch A1–E）

### 3.1 主维度扫描：C=64, OC=64, K=3, pad=1, H=16（batch A1/A2/A3，W=1..64）

| W 范围 | OW 余数 (mod 16) | 结果 |
|---|---|---|
| 1..16 | 1..16 | **PASS** |
| 17..28 | 1..12 | **FAIL** |
| 29..32 | 13,14,15,0 | **PASS** |
| 33..44 | 1..12 | **FAIL** |
| 45..48 | 13,14,15,0 | **PASS** |
| 49..60 | 1..12 | **FAIL** |
| 61..64 | 13,14,15,0 | **PASS** |

即该配置下 **PASS ⇔ OW≤16 或 OW mod 16 ∈ {0,13,14,15}**（OW=W）。
H 变化（W=56, C64 OC64 K3 p1）：H=8/12/16/20/28 均 FAIL（H32 W56 smem 581632 超限跳过）；
H=16 时 W=56 的坏块数随 H 增（见 3.4 模式）。

### 3.2 其他 K / pad（batch C2, D1, D2, E）

- **K=5, pad=0**（OW=W-4），C64 OC64 H16：PASS W=20(OW16)；FAIL OW=20,24,28,36,52,56,60
  （W=24,28,32,40,56,60,64）。
- **K=5, pad=2**（OW=W），C64 OC64 H16：PASS W=16,32,48；FAIL W=20,28,56。
- **K=3, pad=0**（OW=W-2），C64 OC64 H16：PASS OW=14,15,16,30,46,62（W=16,17,18,32,48,64）；
  FAIL OW=18,22,26,38,54（W=20,24,28,40,56）。→ 与「OW mod16 ∈{0,13,14,15}」一致。
- **K=1**：C64/C128/C256 OC48/64，W=13..64、H=13/16/27 **全 PASS**（含 squeezenet `conv13`
  精确几何 H13 W13 C256 OC48 K1 p0 → PASS）。K=1 目前无 unsafe 观察。

### 3.3 C / OC 维度（batch B1, B2, C1, E）

- C=16 OC=64：W=17,24,32,40,56,64 **全 PASS**。
- C=64 OC=16：W=17,24,40,56 **全 PASS**。
- C=32 OC=64（K3 p1 H16）：PASS W=17,24,32,48,64；FAIL W=33,40,56。
- 对照 C=64 OC=32：PASS W=17,24,32,64；FAIL W=40,56（与 C32 OC64 完全相同）。
- C=64 OC=48：FAIL W=40,56。
- C=128 OC=64：PASS W=16,32；FAIL W=17,28,40。
- 结论：C≥32 且 OC≥32 且 K≥3 时可出现 FAIL；C=16 或 OC=16 未观察到 FAIL（OC=1/2/4/8 未扫）；
  C32/OC64 与 C64/OC32 行为相同，提示与 **每行字节/列 tile 数** 有关，而非单纯 C 或 OC。

### 3.4 坏块模式（tile 粒度：8 行 × 16 列 × 16 通道 OC 块）

- 坏块通常位于每个 OC 块的**最后列 tile** 或特定行 tile；同一 (行tile,列tile) 在不同 OC 块间可
  好坏交替；坏单元值可大至 16800/21415（单 conv ±1 整数理论最大值仅数百），其余 OC 块精确。
- 例：W=17 H16（只剩 1 列有效）：仅 `o0,o2` 的 `r1_c1` 各 128 单元坏（=8 行×1 列×16 通道），`o1,o3` 好。
  W=22/24/28：坏块仍集中在 `r1_c1`（o0,o2）；W=33/44：扩展至 r0c2、r1c1、r1c2 及 o0..o3；
  W=49..60：进一步扩散；W=29..32、45..48、61..64 全好。C32/C64OC32 的坏块模式与之类似但阈值不同
  （W=17,24 反而 PASS）。
- 该模式说明 kernel 内部分块/累加对某些 tile 参数越界或错累加（具体机制待 kc-asm 反汇编确认）。

## 4. 规避验证（batch D1/D2/E：右零 pad 使 OW' 为 16 倍数，输出 slice 回逻辑 OW）

全部 **PASS 且 slice_exact=True**（本地+真机一致，输出精确整数）：

| 配置 | 逻辑 W → 物理 W' | 说明 |
|---|---|---|
| C64 OC64 K3 p1 H16 | 56→64 | W=40→48、W=28→32、W=22→32、W=17→32 同批已验 |
| C64 OC64 K3 p1 H22/H23 | 56→64 | H23 W64 smem 518144（接近上限）；H28 W64 smem 610304 不可行，需行带 H≤23 |
| C64 OC64 K3 p1 H8/H12/H20 | 56→64 | 与 H 无关修复 |
| C64 OC48 K3 p1 H16（超限行带 H16W56） | 56→64 | 修复后 smem 337920 |
| C32 OC64 K3 p1 H16 | 40→48、33→48、56→64 | 未 pad W33 FAIL 对照；align16(OW) 有效 |
| C128 OC64 K3 p1 H16 | 17→32、28→32 | — |
| C64 OC64 K5 p0 H16 | 32→36(OW'=32 slice28/32)、40→52(OW'=48)、60→68、64→68 | 5 例全 PASS |
| C64 OC64 K5 p2 H12/H16 | 56→64(H12)、20→32、28→32 | H16 W56→64 超 smem 跳过 |
| C64 OC64 K3 p0 H16 | 20→34(OW'=32)、28→34、40→50(OW'=48) | 3 例全 PASS |
| OC32/OC48 | 56→64 | 均 PASS |

规避代价：输出列宽变为 `align16(OW)`（可 slice 回逻辑 OW）；输入右 pad 仅改变 TMA 读取（真零），
不影响有效列结果；`p6` 随 `OW'` 增（物理 out 行宽对齐 512），大图可能触发 `p5+p6+p7≥0x80000`，
需配合行带（`_row_split_conv` 的 H 上限）或分块。

## 5. 判据草案（供 kc-guard `xmnpu_conv_geometry.py` 与 lowering 规避）

现有证据下的**保守判据** `check_convsplit_geometry(dtype, H, W, C, OC, KH, KW, pad=0, stride=1, dilation=1)`：

1. 硬约束（既有）：f16（i8 未纳入本矩阵）、`C%16==0`、`OC in {1,2,4,8}` 或 `OC%16==0`、
   `KH==KW`、`stride==dilation==group==1`、总 smem `p5+p6+p7 < 0x80000`；否则 `safe=False`（原因分类）。
2. 已知 **SAFE**（已真机验证覆盖）：
   - `K==1`（C/OC≥16 的已测组合全 PASS）；
   - `OW<=16`（单列 tile，已测 H8..28 C64、C32、C16、K3/K5）；
   - `OW % 16 == 0`（C=16/32/64/128、OC=16/32/48/64、K=1/3/5、pad=0/1/2、H=8..23 全 PASS）；
   - 窄白名单（低置信，可不放行）：C=64,OC=64,K=3,p1 且 `OW%16 ∈ {13,14,15}`（H16 全 PASS；
     C64 OC64 K3p0 的 rem13/14/15（OW=14,15,30,46,62）与 K5p2 OW=32/48 也 PASS）；C=16 或 OC=16。
3. 其余 `OW%16 != 0 且 OW>16 且 K≥3`（C≥32, OC≥32）→ **UNSAFE（需 pad/mask 或禁止）**；
   保守起见把 `K≥3 && OW%16 not in {0}` 全部标 unsafe（会把 C32/OC32 的 W17/24 等实际 PASS 误报，
   但保证不误放行）。
4. 建议（suggestion）：`pad W_input 到 (W + delta)`，`delta = (16 - OW%16)%16`（K=3/5 方核同 pad），
   物理 `OW'=align16(OW)`，conv 后 slice 列 `[:OW]`；若 `p5+p6+p7≥0x80000`，需行带（resnet 实测
   H≤23 可 W64；一般须重新计算 `p5`/smem）。若无法 pad（权重/输入已固定）则禁止该形状执行。

**重要提醒**：resnet18_v2 stage1_conv0（H=28,W=56,C=64,OC=64,K=3,p=1）即落在 UNSAFE 集合；
squeezenet11 的 conv13（K=1）单节点 PASS，其整网 NaN 首坏点来自更早/其他节点（详见 kc-conv/kc-guard
另案）；super_resolution 行带 9 行周期错误与行带 H 有关（band H=13/7/10/21，部分行带 OW=224 为 16 倍数
但行带 H 非 16 倍数时仍可能受坏块影响，需结合本矩阵与 kc-conv 的层分析）。

## 6. 接口约定（给 kc-guard / kc-conv）

- kc-guard `tools/xmnpu_conv_geometry.py` 计划：`check_convsplit_geometry(...) -> (safe, reason, suggestion)`
  可由 guard/preflight 对 plan 中 `convSplitHW.elf` 节点调用；需要 plan 节点携带几何字段（当前 xkg
  `node ... convSplitHW.elf convSplitHW arg=va5/... arg=u32:p5..p19 ...`：p5..p19 为几何/参数，
  另有 TMA struct s0..s4 raw 含 dims/VA；**建议解析 p5..p19 直接还原 H/W/C/OC/K/pad**：
  `p8=OH, p9=OW, Hp=Wp...` 以 GC `conv_node_params` 为准；详见 `tools/xmnpu_graph_compiler.py::conv_node_params`
  与 `tools/xmnpu_conv_ops.py`）。
- 期望 violation code（新）：`E_CONV_GEOMETRY`（或等价）并附 shape/smem/suggestion；已知安全白名单
  与精确 unsafe 规则可先按 §5 实现，后续用 batch 结果扩充白名单。
- 我（kc-ir）后续可提供数据文件 `/tmp/conv_probe/results_all.json`（含 name,H,W,Wlog,C,OC,K,pad,smem,
  exact,ndiff,badtiles,tile_bad）供表驱动单元测试；如需我直接实现判据函数可协调（当前 lead 冻结期我
  仅做笔记/临时脚本，不编辑生产文件）。

## 7. 设备/安全检查记录

- batch A1..E 均单节点、整数输入/权重、`flock .devlock` + `timeout 15`、每批 ≤30（E=20）；全部
  `rc=0/timeout=false`，每例 0.13–0.17s；无重启、无 StreamSync/DeviceSync 异常；adbd 正常。
- 本地 interpret 结果与 numpy 逐位一致（PASS 用例 ndiff=0；FAIL 用例设备错、本地 0）。
- 注：`batch E` 在 20:08 执行，20 例全部 PASS（修复路径验证），未影响设备健康。

## 8. 待解/负责人分工

- kc-asm：`convSplitHW.elf` 反汇编/机制确认（`convSplitHW` 单 block 32 线程；TMA s0/s1/s2/s4 描述符
  与 p0..p19；怀疑列 tile 遍历/共享内存越界或 TMA 边界处理）。
- kc-conv：lowering 规避（宽度 pad+slice、行带 H 约束、smem 余量）与 super_resolution/squeezenet/mobile
  归因；resnet 已知修复候选（pad W→64 slice56），但整图需 lead 放行真机。
- kc-guard：静态守卫集成（§5 判据、白名单、plan 解析、E_CONV_GEOMETRY）。
- kc-model：squeezenet11 首坏点（conv13 单节点 PASS，需结合 conv0 分块/其他节点与设备日志追踪）。

## 9. squeezenet11 冻结 plan（34fd892c）首 NaN 的离线归因（kc-ir，20:38）

1. 本地复现：`compile_model(models/prepared/squeezenet11.onnx, precision=f16)` 生成 plan 1,133,170B，
   sha256 前 16 位 `34fd892c1e922415`，与冻结 plan 一致（1813 nodes / 878 bufs / 349 legacy nodes）。
2. 本地 `GC.interpret`：打补丁 `legacy_ir["inputs"]` 中 `in_data` init 为冻结 `inputs/in_0.bin` hex 后，
   本地 `in_data` fnv64=`d83b947c0e2d1bfd` 与 device.log 完全一致；876 个 env buffer 中仅 127 个与
   device.log fnv 一致（几乎全是 copy2d/输入派生 buffer），所有计算节点（conv/gather/tile/dense）
   因 f16 舍入顺序不同而逐位不同，**不能**用整 hash 直接定位首坏节点。
3. 设备日志全 qNaN 判定：conv13 之后 64 个输出/中间 buffer 为整块 f16 qNaN（`0x7e00`+tail），
   conv0..conv12、relu12、pool2 输出 hash 非全 qNaN；单节点探针已证 conv13（K1 C256 OC48 13×13）
   **PASS**，权重/偏置/idx 常量 hash 与本地一致。
4. plan 中 73 个 conv 节点几何：conv0 由 convgen 分块（W=224 安全）；conv1..conv8、conv10/11/13/14/
   16/17/19/20/22/23/25 为 K1 或 OW≤16（13×13）；**落在本笔记 §5 unsafe 集合的只有**
   `conv9` 与 `conv12`（均 `H27 W27 C32 OC128 K3 p1`，OW=27 mod16=11，C32/OC32 类在 §3.3/§4
   已实测 FAIL 且 pad W→32/48 后 PASS）；其余 K3 宽层 `conv2..6` 为 C=16 或 OW=55 的 C16 路径
   （未观察到 FAIL，但 W55 同属 mod16=7 不可忽略）。
5. 归因链：conv9 先被几何 bug 污染 → conv10/11/12（K1 与 unsafe K3p1）与 concat 传播异常大值 →
   pool2 输出含异常/溢出值（hash 非全 qNaN，但非逐位可判）→ conv13（1×1 对 256 通道求和）
   f16 溢出/Inf-Inf 产生 qNaN，之后所有下游 buffer 全 qNaN。**conv13 不是根因**；建议下一次获批
   诊断 dump `v_squeezenet0_relu9_fwd`/`relu12`/`pool2`（元素值）与 `conv9`/`conv12` 单节点输出验证该链。
6. 预期修复（与 resnet 同源）：lowering 对 unsafe 形状右 pad 输入列并 slice 输出列（align16(OW)），
   同时将 `conv9/conv12` 的 OW=27→32 后（行带 H 需重算 smem）整图即可脱离该 bug；squeezenet 因此
   NaN 属几何 bug 下游现象，不应在 pool/BN/conv13 上另寻根因。

## 10. K=1 同样触发几何 bug（kc-conv2，2026-12-21 22:30 dump C 实证 + 修复）

1. **resnet18_v2 plan `ad2ea1cf…` 三批真机 dump 定位首坏点 = `v_resnetv22_stage2_conv2_fwd`**
   （convgen，1x1 stride2，C=64→OC=128，H=W=56，row chunks 20/20/16? 旧 plan 为 22/22/12，pad=0，OW=56）。
   现场 `/tmp/xmnpu_conv2_work/diag_kconv2_c/`（8 buf，单次持锁 rc=0，log `diag_kconv2_c.out`）：
   - vs 本地 env：s2_conv2 exact=0.2776 max=4.778 bad>0.01=20.74%；s2_conv2__full 20.71%；
     plus0 20.75%；bn2 20.60%；act2 12.57%；conv3_pre 62.25%；
   - **上游 s2_activation1 bad=0（max 0.0011）、s2_activation0 bad=0（max 0.0029）**；
     dev act2==relu(dev bn2) 精确 1.0。→ 首坏即 stage2_conv2，非 conv3/上游。
2. **误差模式与 §3.4/§4 的 stock convSplitHW tile bug 一致（8行×16列×16OC）**：
   full(56×56×128) 列 tile 0 (cols0-15) 全精确 0；tile1/2/3 递增坏（col bad ≈0/670/2410/4200）；
   OC16 块 #3(48-63)、#7(112-127) 所有 tile 恒精确，每 64OC 重复 `[bad,less,bad,exact]`；
   行带内 rows0-7/8-15/16-21 递增（每行 bad ≈1000/1600/2250）。
3. **根因**：width_pad 规避被 `K > 1` 门控（`tools/xmnpu_convgen.py::_plan_conv_geometry` 旧条件
   `if K > 1 and Wf > 16 and Wf % 16 != 0`；`tools/xmnpu_lowering.py::_conv_width_pad_delta` 对
   `KH <= 1` 返回 0）。旧探针矩阵 K=1 只测到 OC≤64（C1_k1_w56_c64oc64 / C1_h27w27c128oc64k1 /
   C1_h16w32c256oc48k1 全 PASS），“K=1 safe”结论不完全；**K=1 在 OW>16 且 OW%16!=0 时同样被击中**
   （OC=128 首次暴露）。同类漏网：resnet `stage3_conv2`（K1 s2 C128→OC256 H=W=28，行带 20+8）；
   `stage4_conv2`（K1 s2 C256→OC512 H=W=14，OW≤16 按现有探针判据安全，未 pad）。
   stage2_conv2 旧节点 n367 u32=`[180224,315392,16384,22,56,22,56,0,0,1,1,0,0,0,1]`：
   p7=16384=128×64×2×1²→K=1；TMA 输入 dims C64,W56,H22；确认并非 K>1 节点或下采样/copy2d 错。
4. **修复**（最小 hunk，2026-12-21 22:35）：
   - `xmnpu_convgen.py::_plan_conv_geometry`：width_pad 条件改为 `if Wf > 16 and Wf % 16 != 0:`
     （去掉 `K > 1`；注释更新为 K≥1，含 convgen xpad→单/行带 conv→下采样 copy2d 的尺寸仍用
     W_canon/W_conv，数学等价）；
   - `xmnpu_lowering.py::_conv_width_pad_delta`：`if KH != KW or KH < 1: return 0`（允许 K=1；
     仅 stride1/dilation1/对称 pad 分支进入；stride≥2 走 convgen）。
   - 新 resnet plan sha256 `11c443dc4faa4e7e68112c2337de96161c19a647b16bb7f03b423046fcd298cf`
     （2,008,115 B，2978 node；convgen 新节点：stage2_conv2 n368/n371/n374 u32 Wp=64，行带 20/20/16；
     stage3_conv2 n532/n535 u32 Wp=32，行带 18/10；均 OW'=16 对齐）。
   - 本地：`--local-only` PASS（max_abs 0.01483、fail 0），guard strict 0 errors/608 waived；
     conv_graph 12/12、onnx_conv 9/9、qconv 19/19、groupconv 8/8、gather 12/12、lowering 82/82、
     QA 26/26。**真机重跑待 lead 放行**。
    - 注：guard 测试 79 项中仅 `test_reviewed_p1_tileir_v2c_elfs` 失败（v2c 3 ELF 未登记，属 kc-guard
      task-63 进程，与本修复无关）。

## 11. squeezenet conv21/24 小宽度 K=3 根因 + 全 K≥1 pad 规则（kc-conv2，2026-12-22 00:2x；kc-ir 落盘 00:40）

1. **squeeze 旧 plan `ca5e3591…` 首 NaN 根因 = conv21/24（未 pad 小宽度 K=3）**：
   conv21/24 为 H=13 W=13 C=64 OC=256 K=3 pad=1（OW=13），conv15/18 为 H=13 W=13 C=48 OC=192
   （OW=13）。旧 lowering 对 `OW<=16`（及 K=1）有“小宽度/宽豁免”，未套 width_pad；convgen
   旧条件同样漏掉，真机对 H13 W13 K3 p1 直接跑原生 `convSplitHW`。
2. **单节点探针 G（设备，持锁/timeout/健康）** `/tmp/xmnpu_conv2_work/probe_G/probe_G.json`
   （脚本 `probe_G.py`；p5/p6/p7 为 convSplitHW 共享内存三区）：
   - G1 h13 w13 c48 oc192 k3 p1 unpadded → **PASS exact**（p5=23040 p6=66560 p7=165888
     smem=255488）；注意旧草稿曾误记 G1 FAIL，以本行 PASS 为准；guard 对 G1 仍是保守
     `E_CONV_GEOMETRY`（evidence 勿写成 G1 FAIL）。
   - G2 h13 w13 c64 oc256 k3 p1 unpadded → **FAIL** ndiff=15646/43264 (36.2%) max_abs=1056，
     bad_rows 1..12（p5=30720 p6=86528 p7=294912 smem=412160）。
   - G3 同 G2 几何 + 右 pad W13→16（输出 slice 回 13）→ **PASS exact**
     （p5=61440 p6=106496 p7=294912 smem=462848）。
   - G4 h13 w16 c64 oc256 k3 p1 全输出 → **PASS exact**。
   - G5 h13 w13 c64 oc64 k3 p1 unpadded → **PASS exact**。
   即同一 K=3 小宽度下 48→192/64→64 碰巧过、64→256 被击中；`OW<=16` 不构成安全豁免。
3. **统一修复规则（kc-conv2 已落盘，8 模型新 plan 本地 PASS、guard errors=0）**：
   - 所有方核 K≥1（KH==KW）且 OW（或 Wf）%16!=0 一律右 pad 到 16 对齐再输出 slice；
     不再有 K=1 / OW≤16 / OC 大小豁免。非方核仍不支持（`KH!=KW → delta 0`，fallback convgen）；
   - `tools/xmnpu_convgen.py::_plan_conv_geometry` L376-378 无条件
     `if Wf % 16 != 0: width_pad = (-int(Wf)) % 16`（移除 `Wf > 16` 与 K>1 门控）；
   - `tools/xmnpu_lowering.py::_conv_width_pad_delta` L2344-2369 仅剩
     `KH!=KW or KH<1 → 0` 与 `OW%16==0 → 0`。
4. **新 plan sha256**：squeezenet11 `8629fa11a0993d732b19704990a037c3a0ddcbaf73be25ac4ce7f2f68d63bcde`
   （1,357,014 B，938 bufs，2176 nodes）；resnet18_v2
   `1c7db427d8212f93be8e46e668f99a00db20cd23fa41183b938d4ff4eac5d680`（2,197,441 B，864 bufs，
   3242 nodes）。8 模型新 plan 本地 PASS；真机队列由 lead 冻结放行中。
5. **证据**：dump S/T 与比较 `/tmp/xmnpu_conv2_work/diag_kconv2_s|t/`（含 `compare*.json`、S 的
   `compare_S.json`/`s2_conv0.bin`…）、`reg/recompile_all.log`、`plan_diff2.json`；单节点
   `probe_G/probe_G.json`。kc-guard §9.24 可引 §11 + probe_G.json（G1 PASS）。
