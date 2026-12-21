# convSplitHW K=1 W14 输出覆写权重 SMEM 机制分析（task-58，离线）

日期：2026-12-22；负责：kc-asm。数据来源：kc-conv2/kc-ir 真机探针
`/tmp/conv_probe_kconv2/cases/*`（`got.npy`/`in.bin`/`w.bin`/`plan.xkg`）、
`/tmp/conv_probe_kconv2/batch_K1big*.json`、`/tmp/xmnpu_conv2_work/probe_G.*`，
以及 task-49 的 `notes/xmnpu-conv-split-smem.md` 与 stock ELF 反汇编。
本任务未新触设备；所有反演均在主机用保存的输出完成。

## 1. 现象（K=1 f16 探针矩阵）

`batch_K1big*.json` 中（f16, K=1, pad=0, stride=1, W=14，除非另注）：

| case | H | W | C | OC | 结果 |
|---|---:|---:|---:|---:|---|
| P1 | 11 | 14 | 256 | 512 | FAIL（bad_oc 192..511） |
| P5 | 11 | 14 | 256 | 384 | FAIL（仅 tile 12/16/20 各 14 个 OC） |
| P9 | 11 | 14 | 128 | 512 | FAIL（bad_oc 192..511） |
| P10 | 11 | 14 | 256 | 512 | FAIL（同 P1） |
| Q3 | 12 | 14 | 128 | 512 | FAIL（bad_oc 256..511） |
| Q4 | 13 | 14 | 128 | 512 | FAIL（bad_oc 320..511） |
| Q6 | 14 | 14 | 128 | 512 | FAIL（bad_oc 384..511） |
| P11 | 10 | 14 | 256 | 512 | PASS |
| P2 | 3 | 14 | 256 | 512 | PASS |
| P3/P4 | 11 | 14 | 256 | 256/192 | PASS |
| Q1/Q2/Q5 | 11 | 14 | 256 | 320/352/448 | PASS |
| P7 | 11 | 13 | 256 | 512 | PASS |
| P8 | 8 | 16 | 256 | 512 | PASS |
| Q7 | 11 | 15 | 256 | 256 | PASS |
| P12 | 11 | 14→16 pad | 256 | 256 | PASS（右零 pad 到 16 倍数 + slice） |

另有 G2（K=3 pad=1 H=13 W=13 C=64 OC=256）FAIL，G1/G5/G3/G4 PASS，与 kc-ir
`notes/xmnpu-conv-geometry.md` 一致。

## 2. 反演：输出最后一行被写入权重 C-block0

对 P1 的 `got.npy`，用其余通道权重扣除后的已知贡献，解
`Y - X[:,16:] W[:,16:]^T = X[:,:16] Weff^T`（每 OC 对 16 个输入通道最小二乘，
残差 0 量级 `1e-12`；C 维欠定时只把 ci0..15 当未知量，可唯一反演):

- 对 bad_oc ∈ [192,511]，`Weff[oc, ci0:16]` **并不等于**原权重，而是等于
  **输出最后一行** `exp[OH-1, w, ost:ost+16]`（16 个连续输出通道在某一个 w 的
  f16 向量），`w` 在 0..15 中按固定置换选取；原权重 ci>=16（`Weff[:,16:]`）
  保持原值，残差为 0（即 C-block1 及以后没有被破坏，ocs<192 也逐位正确）。
- 每个 16-OC tile 的 16 行中，恰有 14 行被覆写，剩下 2 行保持正确；被覆写的
  14 行对应有效列 w=0..13，未覆写的 2 行对应 pad 列 w=14,15（说明引擎按
  16 列宽写 staging，但不写无效 pad slot，或置换把 pad 槽跳过）。
- 映射是逐 tile 的源 OC 块 `b = t - t0`：P1 的 tile 12..23 直接由源块
  0..11 的最后一行覆盖；tile 24..31 的源块 12..19 本身已是坏输出，产生二阶
  /级联失配（112 个 OC 不再等于原 `exp` 最后一行），与 bad_oc 末段一致。
- 起点 `t0` 随 OH 精确移动：H11→12，H12→16，H13→20，H14→24，即
  **`t0 = 4 * (OH - 8)`**（每 tile 512B；等价覆写起点在权重区字节偏移
  `2048*(OH-8)`，OC512 时 bad_oc 为 `[t0*16, 512)`）。
- P5（H11 W14 C256 OC384）：只有 tile 12/16/20 被破坏（各 14 个 OC），
  其源块分别吻合 b=3/7/11（步长 4，隔 3 个 tile 出现一次）。按 OC384 的
  `p6` 行字节 `align512(14*384*2)=10752` 与 16 列行 `16*384*2=12288` 算，
  16 列行差为 1536B/行，H11 的溢出起点为 `10*12288 - 11*10752 = 4608B =
  9 个 512B tile`，与“稀疏 tile 12/16/20”不直接吻合 → **OC384 的稀疏
  映射尚未解释**，是当前机制模型的未决点。

## 3. 地址算术：与 16 列对齐的行宽一致

task-49 已确认 `p5,p6,p7` 是三块 SMEM 大小，按
`[输入 0..p5) / 输出 p5..p5+p6) / 权重 p5+p6..p5+p6+p7)` 连续排布（内核
将 p5/p6/p7 读入 s15/s13/s12，d00/06 推算 `p5+p6` 与 `p5+p6+p7`）。
对 W14、OC512：`p6 = OH * align512(14*512*2) = OH*14336`。

若输出最后一行由固定引擎按 **16 列宽的 tile 行** 写入，最后一行起始位置为
`输出基址 + (OH-1) * (16 * OC * 2) = 输出基址 + (OH-1)*16384`；它相对权重
基址 `输出基址 + p6` 的偏移为：

```
(OH-1)*16384 - OH*14336 = 2048*(OH-8) 字节 = 4*(OH-8) 个 512B weight tile
```

这恰好给出 H11→tile12、H12→16、H13→20、H14→24 的实测 `t0`（OC512 的
C-block0 中每 16-OC tile = 16*16*2=512B）。权重布局为 `[cb][oc][16]`，
所以 C-block0 的覆盖范围是 `oc = t0*16 .. 511`，这与实测 bad_oc 完全一致。

因此最一致的机制表述为：
**固定功能卷积引擎在 f16 写输出 staging 时使用 16 列对齐的行跨度（或在
OW=14 时产生 16 列宽的 staging 行），而分配/参数 `p6` 只按紧致
`align512(OW*OC*2)` 计算；最后一行因此越过 p6 末尾写入紧随其后的权重区
C-block0，按输出 OC 块顺序覆盖后面的权重块；后续 OC 块用被覆写的
ci0..15 权重完成卷积，输出全行/全列错误，并可在链式处理中把坏输出继续
写进更后面的权重块（二阶失配）。**

但以下三个已知反例说明“16 列行跨度”不是完整判据，必须保留：
1. **W13 OC512 H11（P7）PASS**、W15/W16 PASS；同样存在 16 列行跨度时
   P7 应有更大 overrun，却精确通过。说明写回路径对列宽/余数有额外分支
   或不同的 TMA 盒处理。
2. **H10 W14 OC512（P11）PASS**、H3 PASS，而 H11 起才 FAIL；按上式
   H10 也应溢出 4096B（tile8 起），但输出逐位正确，说明还有行数相关
   阈值（例如行带/TMA 盒高度或 staging 缓冲边界条件）。
3. **OC384（P5）非连续稀疏损坏**，与简单线性溢出模型不符；OC 大小
   影响的是分块/循环结构，也会改变被破坏的 tile 集合；OC 从语义上也不
   单调（192/256/320/352/448 PASS，384/512 FAIL）。

这些未决点需要能观察 SMEM/TMA 传输的探针或完整解码 OP50/OP51/f00/f10
才能闭环；本任务未触设备。

## 4. 对 guard / lowering 的结论与建议

1. **不要用“溢出字节数>0”或 OC 阈值做判据**：证据显示触发集合在 OC
   上非单调、W=13/15/16 与 H≤10 会豁免，且 OC384 出现稀疏 tile 破坏。
2. **保留 fail-closed 统一判据**（与 `tools/xmnpu_conv_geometry.py` 当前
   实现一致）：
   - 基础硬约束：f16(及待验证的 i8) C%16==0、OC in {1,2,4,8}∪%16==0、
     方核、stride/dilation/group==1、`p5+p6+p7 < 0x80000`；
   - 几何：`K>=1 && full-res OW%16 != 0 && OC > 64` → unsafe
     （stride2 用全分辨率 OW；K=1 的 OC>64 也包含，覆盖 H11 W14 OC384/512、
     G2 W13 OC256 等）；
   - 已由探针验证安全的保留类：full-res `OW%16==0`（任意这些 K/OC 探针）、
     K=1 && OC<=64、K>=2 && OW<=16 && OC<=64、OC<=64 时 C==16 或 OC==16。
     这是保守规则（G1 C48 OC192 W13 PASS 仍会被拒，属有意 fail-closed）。
3. **修复建议仍为宽度对齐**：对 unsafe 节点右 pad 到
   `align16(full-res OW)` 并 slice（P12、G3/G4 已验证），或把该节点走
   width-pad lowering/转成 kc-conv 的 pad 路径；仅加 `--split-hw`/行带不够
   （K=1 W14 的损坏按 OC 块，不随行带消失，除非改变整个输出宽度）。
4. **kc-elem 内核内循环/多 TMA 对齐结论**：现有 stock 固定功能 conv 已由
   OP50/OP51/f00/f10/c00 配置，并非 `a00/a20` 向量 TMA；我们的图/内核
   方案仍走 **plan 级 band/节点链**，不在新内核里做循环或多 TMA，除既有
   stock copyKernel/fillKernel 的 counted_loop_v1 外无反例。

## 5. 文件与复现

- 输入证据：`/tmp/conv_probe_kconv2/cases/*/{plan.xkg,in.bin,w.bin,got.npy}`、
  `/tmp/conv_probe_kconv2/batch_K1big*.json`、`/tmp/conv_full.txt`。
- 本文：`notes/xmnpu-convsplithw-mechanism.md`。
- 相关既有文档：`notes/xmnpu-conv-split-smem.md`（task-49）、
  `notes/xmnpu-conv-geometry.md`（kc-ir 几何矩阵）、
  `tools/xmnpu_conv_geometry.py`（guard 判据实现）。

## 6. 结尾闭环同步（kc-conv2，2026-12-22 00:40）

kc-conv2 确认 squeezenet11 旧 plan `ca5e3591` 全 NaN 的根因就是小宽度方核
`K>=1 & OW%16!=0 & OC>64` 未 pad 直接走 stock convSplitHW。单节点真机探针 G：
G1（H13W13C48OC192K3p1 未 pad）PASS；G2（C64OC256 未 pad）FAIL
（ndiff 36.2%, max_abs 1056, rows 1..12）；G3（G2+padW16+slice）PASS exact；
G4（W16 full）PASS；G5（OC64 未 pad）PASS。kc-conv2 已在
`tools/xmnpu_convgen.py::_plan_conv_geometry`（所有方核 `Wf%16!=0` 无条件 pad）
与 `tools/xmnpu_lowering.py::_conv_width_pad_delta`（删除小宽度/K1 豁免）
修复，8 模型本地 PASS（squeeze 新 plan `8629fa11…`、resnet 新 `1c7db427…`），
kc-ir 补 `notes/xmnpu-conv-geometry.md` §11，kc-guard 规则已同步更新。
这与本文的建议（fail-closed 守卫 + width-pad 规避）一致。
