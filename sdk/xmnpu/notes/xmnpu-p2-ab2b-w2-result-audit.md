# Q46：AB2b-W2 单窗失败结果——主机侧独立复核

- 窗口 ts 20261229_011000（01:06:53–54），variant ProbeAb2bW2D2K1N512F32（B box8+dispatch=2/K=1 单节点），compare FAIL。
- 复核方式：只读离线字节级/行级复算（tools/mlvenv/bin/python）；不触设备、不改代码、不 push。
- 工作树 `.worktrees/qwen_ab2b_w2_result_audit`（分支 qwen/p2-ab2b-w2-result-audit，基线 main cf7dcee）。
- 证据：主仓 `artifacts/xmnpu/qa/ab2b_w2_evidence_20261229_011000/`（与 ds worktree 证据目录 cmp 逐字节一致 9/9）+ `artifacts/xmnpu/p2gemm_static/ab2b_w2/`；ds 记录 f8c9771 `notes/xmnpu-p2-ab2b-w2.md`。
- W2 主机单测 18/18 通过（临时 checkout ds 分支代码入本工作树运行，跑完清理，worktree 干净）。

## 1. 验证表（pin vs 复算，全部通过）

| # | 项目 | pin（前 8 位） | 复算 | 结论 |
|---|---|---|---|---|
| 1 | ELF | 1b34824c | 一致 | ✓ |
| 2 | plan .xkg | 2b82b539 | 一致 | ✓ |
| 3 | input.bin | e7a0f11f | 一致 | ✓ |
| 4 | expected.bin | ecb21665 | 一致 | ✓ |
| 5 | meta.json | 30273084 | 一致 | ✓ |
| 6 | SHA256SUMS | cf793a1e | 一致 | ✓ |
| 7 | out.bin 全 16384B | 61b974a5 | 一致 | ✓ |
| 8 | out[0:4096] | be5f395d | 一致 | ✓ |
| 9 | row0 | 589d7245 | 一致 | ✓ |
| 10 | row1 | 43e7765b | 一致 | ✓ |
| 11 | result/FROZEN/runner/health×2/guard_summary/run script | 8 项 | 全一致 | ✓ |
| 12 | rows2..7 全零 | — | 6×2048B 全 0x00 | ✓ |
| 13 | row0 == 2*B0 | ds 声称 | 逐位精确（512 lane） | ✓ |
| 14 | row1 == 3*B0（预期） | ds 声称 | 不成立（448/512 lane 异） | ✓ FAIL 主因 |
| 15 | row1 == 3*B1 == 6*B0 == 2*B2 | ds 声称 | 三者均逐位精确 | ✓ |
| 16 | row1 == 3*B7（canary） | ds 声称 | 不成立 | ✓ |
| 17 | NaN/Inf 计数 | 0 | out/expected 均 0 | ✓ |
| 18 | FROZEN/result 一致 | — | failed_at=compare、pins、ts、error 全合 | ✓ |
| 19 | attempts/retry/variant_switch | 1/false/false | 一致 | ✓ |
| 20 | health/boot_id/cleanup | — | boot_id 前后同、uid=0、problems=[]、cleanup rc=0 | ✓ |
| 21 | compare_range/undefined_rows | out[0:4096]/rows 2..7 | 与 result.json 合 | ✓ |
| 22 | runner.output == runner.txt | — | 一致 | ✓ |

## 2. 行级复算细节（f32 两步舍入 rn(0+rn(A·B))）

- 输入布局（input.bin=buf ab 32768B）：A@0（A[0,0]=2.0、A[1,0]=3.0，rows2..7 全零，无其它非零 lane）；B@16384（B0=sentinel(-0.0,2,-2,0.5,-0.5,1,3,-1) 平铺 64×；B_r=(r+1)*B0 逐位 r=1..7）。
- expected.bin=concat(rn(0+rn(2*B0)), rn(0+rn(3*B0)))，sha ecb21665 ✓。
- out row0：逐位 = 2*B0 = expected row0（512 lane 字节全等）。
- out row1：逐位 = 6*B0 = 3*B1 = 2*B2；≠ 3*B0（预期）。前 8 值 [0,12,-12,3,-3,6,18,-6] 合 ds 记录。lane0 双方 +0.0（rn(+0.0+-0.0)=+0.0）；448 lane 异（7 lane×64 组）。
- (A 行,B 行) 候选枚举：仅 (d=0,r=2) 与 (d=1,r=1) 两对逐位匹配 row1。
- rows2..7 全零字节（C rows2..7 未写，合 dispatch=2 仅 block 0/1）。

## 3. 竞争假设表

| 假设 | 预言 row1 | W2 观测 | 状态 |
|---|---|---|---|
| H0 A+1,B+0（原预期）：A1*B0 | 3*B0 | 6*B0 | 否证 |
| H1 A/B/C 均偏移 d 行：A1*B1 | 3*(2*B0)=6*B0 | 6*B0 | 一致，不能唯一确认 |
| H2 A 不偏移、B 偏移 2d 行：A0*B2 | 2*(3*B0)=6*B0 | 6*B0 | 一致，不能唯一确认 |
| H3 偏移 d×box_rows（B 偏 8 行→OOB） | 垃圾/NaN/零/hang | 精确倍数、无 NaN | 否证 |
| H4 B 偏移 clamp 到 B7 | 3*B7=24*B0 | 6*B0 | 否证（canary_b7=False） |
| H5 C store 不偏移（block1 覆写 C row0） | row0=6*B0 | row0=2*B0 | 否证→C store 行偏移=1 确证 |

- C row1 被写且 row0 完好 → C store 行偏移=d（block1→row1）为字节级证明。
- 源行偏移（A/B）由输出值推断；H1/H2 因线性 canary 碰撞（3*B1=2*B2=6*B0）不可区分。
- 偏移施加位置（TMA 源行选择 vs VMEM 读地址 vs 描述符立即数）本窗不可区分——两机制对单行读取预言相同输出。
- dispatch=2 仅观测 block1，不能定偏移函数形式（d vs 2d vs d+1）；需 dispatch≥3 或 W4a。
- 证据等级：源行偏移=推断（L2）；C 行偏移=证明（L1）；「dispatch 行偏移」不可写为已完全证明的硬件规律，泛化到其他几何/dispatch 未证（L3）。

## 4. 证据强度与缺口

- L1 字节级证明：14 SHA 全对；row0=2*B0；row1=6*B0=3*B1=2*B2；rows2..7 全零；无 NaN；C row1 写/row0 完好；输入布局；expected=oracle；FROZEN/result 一致；无重试；健康/清理正常。
- L2 推断（一致但未直接测量）：源行偏移发生；「B 读取仍在 8 行缓冲内」（无内存 trace，由无异常+精确值推断，ds 笔记亦标推断）。
- L3 不可区分：H1 vs H2；偏移机制；偏移函数形式；跨几何/dispatch 泛化。
- 证据完整性问题（均低严重度，不影响数据可信）：
  1. result.json evidence_dir 指向 ds worktree 路径（.worktrees/ds_ab2b_w2/…），主仓副本在 artifacts/xmnpu/qa/ab2b_w2_evidence_20261229_011000/（归档时目录改名）；逐字节一致但字段不解析到主仓路径。
  2. guard_summary.txt 含「device NOT RUN」——为 guard 注册时冻结的静态政策字符串（tools/xmnpu_guard.py:872）+plan 头注释，非对窗执行的断言；窗实际已执行（result.json 有设备执行/pull 记录）。文案易误导后续读者。
  3. runner RESULT_MATRIX 5 条 vs 生成器/笔记 6 条——runner 缺「row1=3*B_r (r=1..6)」行（恰为观测情形），故 runner classification=garbage_or_other（笔记矩阵应归「dispatch 选 B 源行」）。ds 笔记已承认；自动分类与人工矩阵不一致。
  4. meta.json contract.sha256.meta=794b25f3… 为去 contract 包装后 meta 的自哈希（已验证一致），实际文件 sha=30273084… 含包装——有意自引用设计，非不一致，宜注明防后续误报。
  5. ds 笔记称「exit code=2」：代码路径支持（main() 非 ok 返回 2），但证据文件未直接记录进程退出码（result.json runner.rc=0 指 adb 调用）。
  6. Q45 G1（中危）适用 W3：W3 runbook 引用 runner sha 6cccfb7a… 为仓库副本 sha；2026-12-23 锁下设备实测二进制=ae37d85a…；须窗前沿持锁重测设备 runner SHA，不符 fail-closed。

## 5. W3 设计约束与建议

- W3 设计（beam/p2-ab2b-w3-design @ 4cd20e6）非线性哨兵：A[d,0]=2^(d+1)、B[r,0]=1.0、B[r,1]=r+2.0。复核确认：lane0=A_used 直接得 A 行索引；lane1/lane0=r+2 得 B 行索引；值 ≤2304 f32 精确；8 个 A 值互异、8 个 B 比值互异 → (A 行,B 行) 唯一确定，解 W2 H1/H2 歧义（L=4,R=3→H1；L=2,R=4→H2）。设计成立。
- 约束/缺口：
  1. W3 不能区分偏移施加位置（TMA 源 vs VMEM 读地址）——两机制预言相同输出；需 K≥2 或多行读取探针。
  2. W3（dispatch=2）仅观测 block1，不能定偏移函数形式（d vs 2d）；需 dispatch≥3（W4a dispatch=8）外推。
  3. 判读矩阵未显式覆盖 A 偏移≥2（L=8）情形（dispatch=2 下概率低，但矩阵应留「other」分支）。
  4. K=1、acc=0：rn(a*b+0)=rn(a*b)，FMA 与两步舍入数学不可区分——W3 不解 FMA 问题（同 W2 限制）；需 K≥2 或非零 acc。
  5. B[r,0]=1.0 全行相同：若硬件读 B 行但 lane0 被其它行污染无法察觉；现设计用 lane1 比值规避 A/B 读出混淆，可接受；建议 lane0 亦带行标识（需独立 lane，避免 lane0=A_used*(r+1) 混淆）。
  6. W3 通过≠生产可用≠Gate M2；W4a/W4b 以 W3 结果为门，W3 内不执行 W4、无 OOB/hang。

## 6. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
# SHA 验证（manifest 跨两目录，逐条对各自目录复算）
cd artifacts/xmnpu/p2gemm_static/ab2b_w2 && sha256sum probe_* tma_* meta.json SHA256SUMS
cd ../../qa/ab2b_w2_evidence_20261229_011000 && sha256sum FROZEN.json guard_summary.txt health_*.json out.bin result.json run_*.sh runner.txt
# 行级复算：tools/mlvenv/bin/python 读 input.bin/out.bin/expected.bin
#   A@0、B@16384；row0==2*B0；row1==3*B1==6*B0==2*B2；rows2..7 全零；NaN/Inf 计数；exact equality
# W2 单测 18/18（临时 checkout ds 代码，跑完清理）
git checkout ds/p2-ab2b-w2 -- tools/xmnpu_p2_tma_probe_w2.py tools/xmnpu_p2_tma_probe_w2_run.py tools/test_xmnpu_p2_tma_probe_w2.py tools/xmnpu_guard.py
TMPDIR=$PWD/.tmp tools/mlvenv/bin/python -m unittest tools.test_xmnpu_p2_tma_probe_w2 -v
git reset -q HEAD -- tools/xmnpu_guard.py tools/xmnpu_p2_tma_probe_w2.py tools/xmnpu_p2_tma_probe_w2_run.py tools/test_xmnpu_p2_tma_probe_w2.py
rm -f tools/xmnpu_p2_tma_probe_w2.py tools/xmnpu_p2_tma_probe_w2_run.py tools/test_xmnpu_p2_tma_probe_w2.py
git checkout -- tools/xmnpu_guard.py && rm -rf .tmp && git status --short
```

---
_复核：Q46 本地 Qwen 子代理，2026-12-29。只读离线；未触设备、未改代码、未 push。ds 报告与证据无实质出入；上述 6 项为低严重度文案/归档/分类不一致，均不影响数据可信度。_