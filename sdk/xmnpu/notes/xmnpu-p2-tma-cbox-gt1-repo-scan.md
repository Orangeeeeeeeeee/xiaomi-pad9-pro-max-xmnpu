# Q98 全仓/可读工作区盲区扫描：3-desc C box>1 非探针权威样例

> 任务 Q98（lead m00003）：主机只读离线扫描全仓 + 可读工作区，寻找 3 描述符模板中 C box>1
> （或 f10 bits3:1≠3 的 C_SETUP 变体）的**非探针权威样例**，为 P0-B（C box2）提供依据。基线 `82d8120`。
> 仅新增本笔记并提交；不触设备/不改代码/不 push。

## 结论

**零命中。** 扫描 262,477 个文本文件（22,919 含 TMA 标记、5,549,696 条 node 行）+ 厂商库/ELF：
- **3-desc（a/b/c DemoAdd）C box>1：仅 2 例，均为 P0-B 探针笔记**（`notes/xmnpu-p2-ab2b-p0b-cbox2.md`
  及 sdk 镜像，kernel `ProbeAb2bB8M8K8N512F32`，c_p1=2）；**非探针 0 例**。
- **3-desc C_SETUP f10 bits3:1≠3 变体：0 例。** 厂商库 libxnnl（sha `c3f96635`，8.7MB）f10 C_SETUP 仅
  `0x1006`×3（3-desc，bits3:1=3）、`0x100c`×67（2-desc，bits3:1=6）、`0x1a00e`×12（gather，bits3:1=7）；
  所有 3-desc DemoAdd ELF（elf22_DemoAddKernel、demo_add_f16_copy、exactconv_fp8、elem 等）C f10 恒 `0x1006`。
- 其余 4,909 个 C box>1 命中均为 **1-desc 或 2-desc**（tmaloop/staticn 单描述符 C 实验 box 2–8、gemm_ab
  2-desc A+C box=8 且全判探针），**非 3-desc DemoAdd 模板**，不可迁移为 P0-B 依据。

## 扫描覆盖与计数

- Part A 文本计划（`/tmp/q98_planscan.py`）：根 = 主仓（排除 .git/.worktrees/.review_wt）+ `xmnpu_worktrees`；
  扩展名 .xkg/.txt/.json/.md/.py/.c/.h 等；>20MB 跳过。files=262477，marker=22919，node=5549696；
  desc 分布 3-desc=5,045,203 / 1-desc=486,608 / 2-desc=17,883；3-desc a/b/c 节点 10 个，C box>1 仅上述 2 探针例。
- Part B ELF/二进制（`/tmp/q98_elfscan.py`）：厂商库按 sha256 去重（libxnumd 4 份同源跳过）；libxnnl f00
  `0x1b010`×24（DemoAdd A）、`0x1700c`×60（stock A box8）；mac-analysis 66 ELF 中 DemoAdd 族 C f10=0x1006；
  AINR `extracted_npu_elfs_full` 3 mida 无 f00_1b010/f10_1006（与 field-evidence §10.1 一致：AINR 族非 DemoAdd 3-desc）。
- 探针单独统计：abc Cbox>1 的 2 例判探针（路径含 p0b/ab2b）；2-desc Cbox>1 全判探针（gemm_ab），避免误当权威。

## 候选清单（0 权威结果）

| 候选 | 类型 | C box | 判定 |
|---|---|---|---|
| `notes/xmnpu-p2-ab2b-p0b-cbox2.md`（+sdk 镜像） | doc/plan | 2 | **探针**（P0-B 契约，非权威） |
| gemm_ab1/ab1b（2-desc A+C） | plan/code | 8 | **探针**，2-desc 非 3-desc |
| p2tmaloop/p2staticn（1-desc C） | meta.json | 2–8 | 非探针但 **1-desc**，非 3-desc DemoAdd |
| 厂商库/ELF 3-desc DemoAdd | ELF | 1（f10=0x1006） | 权威但 **box=1** |

松散 blob 检测在 GroupNorm/Softmax 内核报出 20 个 "flag"（c_f10=0x1d00e/0x2500e 等），但 C 窗均无效
（0xf7/247/13 等非标准窗），判为假阳性（非 DemoAdd 3-desc，0x1b010 为巧合匹配），**不构成权威样例**。

## 对 P0-B / P0-C 的影响

- **P0-B（C box2）维持暂缓**：全仓 + 可读工作区 + 厂商库 + 设备 AINR 样本均无 3-desc C box>1 的非探针权威样例；
  C box>1 仅在探针契约（P0-B 笔记）与 1/2-desc 实验中出现。
- **f10 bits3:1≠3 不可迁移**：bits3:1≠3 的 C_SETUP（0x100c/6=2-desc、0x1a00e/7=gather）属其它模板族，与 3-desc
  DemoAdd（0x1006/3）不同；Q89/Q90 已述 C box 静态不可见、运行时经 populateTmaDescription/tmaConfig 补丁。
- 与既有结论一致：Q88/Q89/Q90、C8 evidence（992 个 3-desc ELF 全 P3[1]=1）、field-evidence §10（AINR 不可审计）。

## 剩余盲区（不作"绝不存在"结论）

1. 大文件跳过（>20MB）：fsr402_full/int8_full 的 plan.xkg（22–118MB）、device.log（71MB）——多为 conv/FSR4
   生产计划（mode 2），非 DemoAdd 3-desc，但未逐行审计。
2. `.bell`（OMDL 容器）未深提取；设备端样本未扫（任务禁触设备）；`o3root1.apk`/`shizuku-base.apk` 未提取。
3. 截断的 `extracted_npu_elfs/*.mida` 解析失败（buffer 不足）。
4. 代码生成的计划（探针 .py 经 build_tma_desc 构造，非字面 node 行）未作文本扫描，改由 ELF 扫描覆盖。

## 建议下一步（最小可查项）

- 若需进一步收窄：可补扫设备 AINR 的 `.bell` 深提取（需设备只读，交 ds 子代理）或提取 APK 内 NPU blob；
  但现有静态证据已足够支持 **P0-B 暂缓**，无需为 C box2 强行找依据。
- 维持 AB2b 现状（C box=1、C_SETUP 23 词、f10=0x1006）为权威 3-desc 模板；P0-B/C box>1 待运行时补丁证据或新设备样本再议。
_扫描脚本/JSON 在 `/tmp/q98_*`（主机临时，不入库）。Q98，2026-12-29。_