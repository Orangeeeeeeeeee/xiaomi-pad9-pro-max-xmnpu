# AB2b 探针证据台账（xmnpu P2 TMA 探针链）

> 状态：整理稿（供 lead/集成与最终报告引用）。基线：主仓 `cf7dcee`（含 R117）；分支 `qwen/p2-ab2b-ledger`。
> Q91 更新（2026-12-29）：基线主仓 `b79b873`（R131）；分支 `qwen/p2-ab2b-ledger-update`；本轮为只读离线核对＋保守校正/追加（详见 §8），不触设备、不改代码/工具、不 push。
> 标注口径：[已验证]=有落盘证据或只读核对；[未验证]=无样本/未上机；[推断]=几何或逻辑推导，无硬件证据。
> 本台账只读整理，不触设备、不写 artifacts；所有设备结果均为历史单窗记录，非本次复测。

## 1. 探针总表

### 1.1 AB2a（3-desc DemoAdd ABI 探针）[已验证]
- 目的/内容：3-desc DemoAdd ABI（slots 0/2/4 + 3×u32 slots 6/7/8）、box 512×1 + dispatch=8、M=8/K=1/N=512 f32；C 全 8 行 16384B 比较。
- 日期/来源：2026-12-24；主仓 `notes/xmnpu-p2-gemm-ab2.md`（298 行）。
- 已验证字段：f00/f10 3-desc 固定值（A=0x1b010、B=0x10、C=0x1006）、box1、dispatch=8、tensor rows 8、ABI 槽位。
- 未验证字段：B box8、3-desc 8 行 C_SETUP、K=8 累加、每行 8 次 MUL/ADD（B 8 行复制掩盖行映射错误）。
- 设备单窗：PASS 2026-12-24 08:27:28；out 16384B 全比较、0.125s、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变、cleanup rc=0、attempts=1。
- Guard：合同 `gemm_probe_ab2a_3desc_f32`（`tools/xmnpu_guard.py:7758`），waived=11（2×ISA_CTRL d4c/06@54,71 + 9×ISA_SYNC d60）。
- 证据落盘：主仓 `artifacts/xmnpu/p2gemm_static/ab2/`（6 文件，SHA 已核对一致）；`artifacts/xmnpu/p2gemm_static/evidence_ab2a_20261224_082728/`（8 文件，out.bin sha==expected）。

### 1.2 Probe-A（B box rows=2 + dispatch=1）[已验证]
- 目的/内容：B TMA `512,2,1:512,2,1,1:512,2,1,1`、B 窗口 [0x2000,0x3000) box 0x1000B；逐字节复用 AB2a ELF（multiply 语义）；只比较 C row0（2048B）。
- 日期/来源：2026-12-28；分支 `ds/p2-tma-probe-a`@`ed1b6a5`；主仓 `notes/xmnpu-p2-tma-probe-a.md`（516 行）。
- 已验证字段：B box2 加载+消费（row0）、C row0 2048B 逐位一致、A/C 几何不变。
- 未验证字段：B row1 加载但不消费；C 全 8 行合同；f00/f10 语义。
- 设备单窗：PASS 2026-12-28 20:21:52；0.12s、out[0:2048]==expected、out_full_sha256 `3a008b10…2400`、C rows1..7 读 +0（硬件写满 8 行但合同只比较 row0）、boot_id 不变、cleanup ok。
- Guard：合同 `tma_probe_a_b2_f32_plan`（`tools/xmnpu_guard.py:7798`），waived=11（复用 AB2a ELF 既有），8 个 nonwaivable `PLAN_TMA_PROBE_A_*` 码；未新增 waiver。
- 证据落盘：笔记称 `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_a_20261228_202152/`——该路径确实缺失；**[Q92 校正 2026-12-29]**：证据目录实际存在于 `artifacts/xmnpu/qa/tma_probe_a_evidence_20261228_202152/`（8 文件，result.json out_full_sha256 `3a008b10…2400` 与 §1.2 一致、ts 与 20:21:52 一致）；原笔记路径/命名有误。

### 1.3 AB2b-B8（B box8 + K=8 静态展开 + dispatch=1）[已验证]
- 目的/内容：B TMA box rows=8 / 0x4000B、B 窗口 [0x8000,0xC000)、K=8 静态展开（8 轮×8 词 MUL+ADD 无 FMA）、192 词/1536B、dispatch=1；C row0 2048B 比较。
- 日期/来源：2026-12-28；分支 `ds/p2-ab2b-b8`@`d199798`（36c2dc2 设计 / e5df020 实现 / d199798 设备证据）；主仓 `notes/xmnpu-p2-ab2b-b8-implementation.md`（166 行）。
- 已验证字段：B box8 + dispatch=1 单窗组合、K=8 展开、C row0 2048B 逐位一致。
- 未验证字段：dispatch×B box8 交互（G3）；C rows1..7 undefined；f00/f10 语义。
- 设备单窗：PASS 2026-12-28 22:54:26；out.bin 16384B sha `0fac0d4a…13af`、out[0:2048]==expected、0.13s、graph-launch avg 1.058ms、boot_id 不变、uptime 932643.35→932643.78 无重启、cleanup rc=0。
- Guard：合同 `tma_probe_ab2b_b8_f32`（`tools/xmnpu_guard.py:7835`）+ `tma_probe_ab2b_b8_f32_plan`（:7841）；waived=18（2×ISA_CTRL + 16×ISA_SYNC，比 AB2a 多 7 个 sync4）；--no-waiver FAIL 18；8 个 nonwaivable `PLAN_AB2B_B8_*` 码（:1751-1758）；新 exact-SHA REVIEWED_P1 条目（:860）。
- 证据落盘：主仓 `artifacts/xmnpu/qa/ab2b_b8_evidence_20261228_225426/`（8 文件存在，7 个证据文件 sha 与目录内 manifest 全部一致）；产物目录 `artifacts/xmnpu/p2gemm_static/ab2b_b8/` 当时记为**主仓实测缺失**（gitignored；manifest 内列有 6 个产物 sha 但文件不在该目录）。**[Q91 校正 2026-12-29]**：该目录现已存在于主仓工作树（gitignored、未提交），6 文件，sha256 复测与 §2 表全部一致（ELF `2c789098…` 3168B、plan `97540bcb…` 1143B、input `b1e6cee6…`、expected `0f858de6…`、meta `8a097505…`）。

### 1.4 AB2b-C8（C box>1 单节点路线）[已验证=阻塞/负证据]
- 结论：BLOCKED。3-desc C_SETUP 恒 23 词、f10=0x1006、C box 恒 1（DemoAdd stock [73:96]）；AB2a/AB2b-B8 共用同一 C_SETUP，C 逐行写出来自 dispatch 而非 C_SETUP 行数。
- 唯一 8 行 C_SETUP 先例在 2-desc unary（`xmnpu_p2_gemm_ab1.AB1_STOCK_WORDS[106:130]`，24 词、f10=0x100c、窗口 0x10000），21/21 对齐前置词全不同，不可搬。
- 候选 C box8 窗口 [0x4000,0x8000) 仅几何不重叠 [推断]，未硬件验证。
- 来源：分支 `ds/p2-ab2b-c8`@`b9abade`：`notes/xmnpu-p2-ab2b-c8.md`（109 行）+ `tools/check_xmnpu_p2_ab2b_c8_blocker.py`（144 行，只读审计 → `c8_blocked=true`、`c8_setup_derivable=false`）；本批次已 cherry-pick 入 `ice/batch-r118`（待 ff main）。
- 负证据：分支 `beam/p2-ab2b-c8-evidence`@`80d526c`：`notes/xmnpu-p2-ab2b-c8-evidence.md`（95 行）——992 可定位 3-desc ELF 全 P3[1]=1、C 恒 box1 f10=0x1006；guard 不校验 p3[1]（仅 `tools/xmnpu_guard.py:9718` 查 p3[2]）。本批次已 cherry-pick 入 `ice/batch-r118`（待 ff main）。
- Guard：无 `ab2b_c8`/`AB2B_C8_` 合同；AB2b-B8 合同未动。

### 1.5 AB2b-M8N（8 节点 × dispatch=1 共享 B box8，全 8 行 C）[已验证=单窗 PASS]
- 目的/内容：绕过 C box8/f10 未解码，用 8 个 dispatch=1 节点（n0..n7）共享同一 B box8（`ab+16384`，0x8000..0xC000），每节点 A/C 各自 `ab+d*2048` / `c+d*2048`；K=8 静态展开 192 词（与 AB2b-B8 body 逐词一致），无 FMA；全 8 行 C（16384B）比较。
- 日期/来源：2026-12-29；分支 `ds/p2-ab2b-m8n` 提交 `b9b4aa5`/`283e60f`/`c734920`；复核 `qwen/p2-ab2b-m8n-review`@`8fb3524`；本批次 cherry-pick 入 `ice/batch-r118`。
- 已验证字段：8 节点共享只读 B box8 + dispatch=1 组合在本次几何下 PASS；A[d,k]=2^(d+k) 行可区分、无行置换/缺行；8 行 16384B 逐字节 bit-exact（sha `6a421aa867a253e59a2b82d7ad8e97a5f8501a5304f6d1ab547049703e382b19`）；runner 单次 attempts=1、无重试/无变体切换。
- 未验证字段：f00/f10 语义；B 窗口 d2000f01 immediate 语义（仍为推断）；K>8/其它几何；8 节点并发/调度顺序（结果按行独立）；通用 GEMM 能力。
- 设备单窗：PASS 2026-12-29 00:39:25–00:39:26（ts `20261229_004200`）；out 16384B 全比较 16384/16384 bit-exact，rc=0 elapsed 0.124s，graph instantiate 1.324ms，graph launch avg 1.144ms（8 节点 1 iter），LaunchGraphAsync/StreamSync/DeviceSync 全 0；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后一致；health before/after ok，`uid=0(root)`，cleanup rc=0。
- Guard：合同 `tma_probe_ab2b_m8k8_f32` / `tma_probe_ab2b_m8k8_f32_plan`（`tools/xmnpu_guard.py`）；waived=18（2×ISA_CTRL d4c/06 + 16×ISA_SYNC d60，同 AB2b-B8 body）；`--no-waiver` FAIL 18（设计预期）。旧 AB2a/Probe-A/AB2b-B8 合同未改。
- 证据落盘：主仓 `artifacts/xmnpu/qa/ab2b_m8n_evidence_20261229_004200/`（8 文件：result.json/out.bin/runner.txt/health_before.json/health_after.json/guard_summary.txt/run_tma_probe_ab2b_m8n.sh/sha256sums.txt）；产物 `artifacts/xmnpu/p2gemm_static/ab2b_m8n/`（6 文件）。**注意**：result.json 内 `evidence_dir` 为执行时 worktree 路径（`.../.worktrees/ds_ab2b_m8n/artifacts/...`），主仓副本路径为 `artifacts/xmnpu/qa/ab2b_m8n_evidence_20261229_004200/`；不改写历史 result.json 字段。

### 1.6 AB2b-W2（B box8 + dispatch=2，K=1 单变量隔离）[已验证=单窗 FAIL（负语义发现）]
- 目的/内容：在 AB2a/AB2b-B8 基础上单变量引入 B box rows=8 + dispatch=2（K=1 单轮 128 词），隔离“dispatch×B box8 行语义”；仅比较 C row0+row1（4096B），rows2..7 未定义。
- 日期/来源：2026-12-29；分支 `ds/p2-ab2b-w2` 提交 `69af46a`/`f8c9771`；安全审计 `qwen/p2-ab2b-w2-safety-audit`@`f0d5719`；本批次 cherry-pick 入 `ice/batch-r118`。
- 已验证字段：dispatch=2 × B box8 在本次几何下 **不复用同一 B row0**；row0 精确等于 `2*B0`（PASS）；row1 实测为 `3*B1`（= `6*B0`，逐字节精确），**不是**预期 `3*B0`；C rows2..7 全零（未写入）；无 NaN/无截断/无异常/无挂死；runner exit code=2（compare FAIL），FROZEN 已生成；attempts=1、无重试/无变体切换。
- 未验证字段：B 行偏移归属（线性 canary 留下 A0·B2 等价歧义）；f00/f10 语义；其它 B 几何/dispatch 组合；通用 K-slice / 通用 GEMM。
- 设备单窗：**FAIL（compare）** 2026-12-29 01:06:53–01:06:54（ts `20261229_011000`）；out 16384B，out[0:4096] sha `be5f395d...` != expected `ecb21665...`；row0 sha `589d7245...` 匹配 expected row0；row1 sha `43e7765b...` = `3*B1`；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后一致；health before/after ok，`uid=0(root)`，cleanup rc=0。**这是负语义发现，不得写成 PASS。**
- Guard：合同 `tma_probe_ab2b_w2_f32` / `tma_probe_ab2b_w2_f32_plan`（`tools/xmnpu_guard.py`）；waived=11（2×ISA_CTRL + 9×ISA_SYNC）；`--no-waiver` FAIL 11（设计预期）。旧合同未改。
- 证据落盘：主仓 `artifacts/xmnpu/qa/ab2b_w2_evidence_20261229_011000/`（9 文件，含 FROZEN.json/result.json/out.bin/runner.txt/health/guard/sha256sums）；产物 `artifacts/xmnpu/p2gemm_static/ab2b_w2/`（6 文件）。**注意**：result.json 内 `evidence_dir` 为执行时 worktree 路径（`.../.worktrees/ds_ab2b_w2/artifacts/...`），主仓副本路径为 `artifacts/xmnpu/qa/ab2b_w2_evidence_20261229_011000/`；不改写历史 result.json 字段。

### 1.7 AB2b-W3（B box8 + dispatch=2，K=1，非线性哨兵 H1）[已验证=单窗 PASS（受控探针）]
- 目的/内容：复用 W2 128 词 ELF（`1b34824c…`，不新增 kernel 词），保持 B box8/B window `0x8000`/A-C window/`f00=0x1b010`/`f10=0x1006`/K=1/dispatch=2/5 条语义行不变；仅替换输入/期望为非线性无碰撞哨兵：A[d,0]=2^(d+1)（d=0..7）、B[r,0]=1、B[r,1]=r+2，H1 期望仅比较 `out[0:4096]`（row0+row1），rows2..7 未定义/不判定。用于区分 W2 线性 canary 的 H1(A+1,B+1)/H2(A+0,B+2) 碰撞。
- 日期/来源：2026-12-29；W3 设计/实现/审计/Q49 `4cd20e6`/`fefea21`/`645efd1`/`0a6d28f`；设备结果记录 `fd9a73b`（本批 R119 集成）。
- 已验证字段：单窗 PASS（exit 0，attempts=1，无重试/无变体切换）；`classification=both_shift_plus1`（H1 确认）；row0=(2,4)、row1=(4,12)，`(L,R)=(4,3)`（A_used=A1=4，B_used=B1 lane1=3）；`out` full 16384B sha `a4d6b2c1e237e7554a511c99818bb8f3efc8834557f769f345efd4b41f696d56`；`out[0:4096]` sha `8d77a91b9d90a46700b2a465ce277d100a96a93b91f710abdf6bdbb0d7ef3a8b` == expected；rows2..7 未定义且不判定；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` before==after；root/health before/after 正常；远端目录清理 ok。
- 未验证字段：rows2..7 语义；f00/f10 真语义；B 窗口 d2000f01 immediate 语义；K>1/其它几何/其它 dispatch 组合；通用 GEMM/生产路径；独立 AINR 复现。
- 设备单窗：PASS 2026-12-29 02:05:00（ts `20261229_020500`）；attempts=1；runner rc=0；out 16384B；compare `out[0:4096]` 逐字节一致。runner sha `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`（179896B）仅记录（Q45 G1 代码级缺口仍在：runner 不校验远端二进制 SHA）。
- Guard/合同：合同 `tma_probe_ab2b_w3_f32` / `tma_probe_ab2b_w3_f32_plan`；W3 plan SHA `c0cedf23a79a9054149d3be2e8feccb5f0f98d65b34873b7df281e5c4a93900e` + marker `P2-AB2b-W3` 唯一绑定；ELF 复用 W2（ELF→W2 模板映射唯一）；`PLAN_AB2B_W3_*` 8 个错误码全不可豁免；strict PASS waived=11（复用 W2 policy waived=2×d4c/06 + 9×d60）；`--no-waiver` FAIL 11。旧 AB2a/Probe-A/B8/M8N/W2 合同与旧 waived 数不变。
- 证据落盘：主仓 `artifacts/xmnpu/qa/ab2b_w3_evidence_20261229_020500/`（8 文件）；产物 `artifacts/xmnpu/p2gemm_static/ab2b_w3/`（6 文件）。result.json 的 `evidence_dir` 为执行时 worktree 路径（历史字段，不改写）；主仓副本路径以本目录为准。
- 低危备注（不阻塞本次 PASS 事实记录）：(4,5) 标签差一（不影响 H1/H2 判别）；health 未含型号/版本；plan 删 marker 后可被 W2 合同放行（SHA 门仍在）；`oob_hang` 仅 dry-run 分类；G1 仍在。

### 1.8 AB2b-W4a（B box8 + dispatch=8，K=1，H1 全 8 行）[已验证=单窗 PASS（受控探针）]

- 目的/内容：复用 W2 128 词 ELF（`1b34824c…`，不新增 kernel 词），几何与 W2/W3 相同、仅 `dispatch=8`；input 与 W3 相同（32768B），expected 由 W3 的 4096B（2 行前缀）扩展为 16384B（全 8 行）；H1 期望 d=0..7：L=2^(d+1)、1 lane=L*(d+2)，undefined_rows=[]。
- 日期/来源：2026-12-29；分支 `ds/p2-ab2b-w4a` 提交 `5965ffb`（实现）、`e8d6391`（设备结果 §10）、`8cfcbb0`（Q53 审计）、`fe37512`（Q54 复核）；本批 R120 集成。
- 已验证字段：单窗 PASS（exit 0，attempts=1、无重试/无变体切换）；`classification=h1_exact`，H1 全 8 行 16384B 逐字节 == expected，`out_full_sha256=66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2`；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后一致；cleanup ok、无 FROZEN。
- 未验证字段：K=8（W4b）；性能/吞吐；多 window 重复性统计；f00/f10 真语义；C box>1；其它几何/dispatch；生产路径/通用 GEMM；独立 AINR 复现。
- 设备单窗：PASS 2026-12-29 03:10:00（ts `20261229_031000`）；attempts=1；runner rc=0；out 16384B；compare 全 8 行逐字节一致。runner sha `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`（179896B）锁内 `sha256sum` 比对（`remote_runner_sha_ok=true`/`recorded_only=false`；单一 pin，升级须同步更新；旧探针 runner 的 G1 缺口另论）；runner SHA 门在 `.devlock` 锁内 fail-closed（缺失 exit 94/不符 exit 95）。
- Guard/合同：合同 `tma_probe_ab2b_w4a_f32` / `tma_probe_ab2b_w4a_f32_plan`；W4a plan SHA `c1a9897517c63a294377ad9fcf6ebb851a519d9256f87840a5c61a425f46dfb9` + marker `P2-AB2b-W4a` 唯一绑定；ELF 复用 W2（ELF→W2 模板映射唯一）；`PLAN_AB2B_W4A_*` 8 个错误码全不可豁免；strict PASS waived=11，`--no-waiver` FAIL 11；旧合同 waived 数不变（AB2a 11、B8 18、M8N 18、W2 11、W3 11）。
- 证据落盘：主仓 `artifacts/xmnpu/qa/ab2b_w4a_evidence_20261229_031000/`（8 文件）；产物 `artifacts/xmnpu/p2gemm_static/ab2b_w4a/`（6 文件：ELF `1b34824c…` 2656B、plan `c1a98975…` 961B、input `379fd698…` 32768B、expected `66878cb4…` 16384B、meta `3d7a8973…` 19287B、SHA256SUMS `f462add7…` 477B）。gitignored，不提交/不修改。
- Q54 复核（主机离线只读）：无 P0/P1，证据 8 文件+静态产物 6 文件 SHA/大小全对、`out.bin` 独立主机复算逐位一致；低-1 归档路径（W4a 笔记 §10 已补注主仓 `artifacts/xmnpu/qa/ab2b_w4a_evidence_20261229_031000/`，两处 8 文件逐字节一致）；低-2 静态产物 `device_verified=false`/plan "device NOT RUN" 为跑前态（非矛盾）；Q53 P2 沿用。
- 低危备注（Q53 审计，非阻断）：d=7 14336B OOB 读（timeout 30s + flock + FROZEN + 无重试 + boot_id 钉扎下可接受）；`device_health` 无型号/版本检查；P2 三项待修：① runner exit 91/92/93 未回显 `RUNNER_RC` → `runner_rc=None` 分类标 `oob_hang`/`failed_at=remote_runner_sha`（fail-closed 但标签误导）；② `classify_output` 的 `short_ok` 死参数、`VALID_OUTPUT_BYTES` 未用；③ W4a 单测仅 mock 健康路径，健康/boot_id/transition/SHA 负例未落测试（审计独立探针 41/41 已证 fail-closed）。

## 2. 关键 SHA256（只读核对）

| 探针 | 产物 | SHA256（完整） |
|---|---|---|
| AB2a | ELF `probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf` 2672B | `7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395` |
| AB2a | plan `gemm_ab2a_m8k1n512.xkg` 757B | `ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed` |
| AB2a | input 32768B | `3efc6fd9a04c5c7987d8a59c2a8a1109b5e6c01c0414cbc8c64dc726a960a5fd` |
| AB2a | expected 16384B | `e751b1614f0e3dd1df206882350a8e7ea1fc938639ceef03b86c369348a081ef` |
| AB2a | meta 30030B | `ca6769d23b9626e276d0f39694d487edc3c8bc90f42d2ea262742b77c5bd49e8` |
| Probe-A | plan `tma_probe_a_b2_f32.xkg` 997B | `7b4dcc324e657aa61a760b04afe61375c4d9b7c3e5f77ba6b0ce3c481fbe5c53` |
| Probe-A | input 32768B | `f01b6e9e9ec580360cbe188bcb22db3fe4d4de9af5dd227387eb747f2c1c75e5` |
| Probe-A | expected 2048B | `7dcc5f80ef94abfd9e20a92be101aca0b2babfc7b9f97b8f0ae469026e856265` |
| AB2b-B8 | ELF `probe_ProbeAb2bB8M8K8N512F32_2c789098ea.elf` 3168B | `2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018` |
| AB2b-B8 | plan `tma_ab2b_b8_m8k8n512.xkg` 1143B | `97540bcba0c7f26afab24a744e83b062365fa7d88028f216866a5037f18c84fd` |
| AB2b-B8 | input 32768B | `b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0` |
| AB2b-B8 | expected 2048B | `0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2` |
| AB2b-B8 | meta 8431B | `8a0975057e35a4d738f8500dd993829632a62492dd2940af756bc3a66e2d1b42` |
| AB2b-W2 | ELF `probe_ProbeAb2bW2D2K1N512F32_1b34824c65.elf` 2656B [Q91 校正：原记 2048B 为笔误，SHA 不变且与落盘文件一致] | `1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b` |
| AB2b-W2 | plan `tma_ab2b_w2_d2k1n512.xkg` 888B [Q91 校正：原记 1193B 为笔误，SHA 不变且与落盘文件一致] | `2b82b539aa21e5373e925104c0682960893a0542646df9cbada1dc2a95f5e61c` |
| AB2b-W2 | input `tma_ab2b_w2_d2k1n512.input.bin` 32768B [Q91 新增] | `e7a0f11f84551d2e63ff971d6c01bf3709858e5969f6d220b8c62ff3f6c7668c` |
| AB2b-W2 | expected 4096B [Q91 新增] | `ecb216656c6900406b1058fa566f8970e836d2cc0546586450cc8c5d9f53033e` |
| AB2b-W2 | out[0:4096]（设备实测，FAIL）[Q91 新增] | `be5f395d8725659ec703ff8e98978d46e99b375d65a77cdd2541d8d72dc0f197` |
| AB2b-W3 | ELF（复用 W2）`probe_ProbeAb2bW2D2K1N512F32_1b34824c65.elf` 2656B [Q91 校正：原记 2048B 为笔误，SHA 不变且与落盘文件一致] | `1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b` |
| AB2b-W3 | plan `tma_ab2b_w3_d2k1n512.xkg` 943B [Q91 校正：原记 1193B 为笔误，SHA 不变且与落盘文件一致] | `c0cedf23a79a9054149d3be2e8feccb5f0f98d65b34873b7df281e5c4a93900e` |
| AB2b-W3 | input `tma_ab2b_w3_d2k1n512.input.bin` 32768B | `379fd6984b1cd456082b03f483d5bb79c3cc880b9c11b74d3187ccb4de8db27c` |
| AB2b-W3 | expected prefix(out[0:4096]) `tma_ab2b_w3_d2k1n512.expected.bin` 4096B | `8d77a91b9d90a46700b2a465ce277d100a96a93b91f710abdf6bdbb0d7ef3a8b` |
| AB2b-W3 | out full（设备实测）16384B | `a4d6b2c1e237e7554a511c99818bb8f3efc8834557f769f345efd4b41f696d56` |
| AB2b-M8N | ELF `probe_ProbeAb2bM8K8N512F32_fa430f5545.elf` 3160B [Q91 新增] | `fa430f55455a38d7edcec9c1e3f64982593b36ff13f710eeb6b13f945ea5ceda` |
| AB2b-M8N | plan `tma_ab2b_m8n_m8k8n512.xkg` 3607B [Q91 新增] | `4293a6750d4421b7ee368d6cf87bf7e2bea829434bb46cbac8461d93f8c41ff5` |
| AB2b-M8N | input `tma_ab2b_m8n_m8k8n512.input.bin` 32768B [Q91 新增] | `b762a11cd095b10cbd441e01152cf7637fc858eedb95291306d4f2d5f5212a3b` |
| AB2b-M8N | expected 16384B [Q91 新增] | `6a421aa867a253e59a2b82d7ad8e97a5f8501a5304f6d1ab547049703e382b19` |
| AB2b-M8N | out full（设备实测）16384B [Q91 新增] | `6a421aa867a253e59a2b82d7ad8e97a5f8501a5304f6d1ab547049703e382b19` |

| AB2b-W4a | ELF（复用 W2）`probe_ProbeAb2bW2D2K1N512F32_1b34824c65.elf` 2656B | `1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b` |
| AB2b-W4a | plan `tma_ab2b_w4a_d8k1n512.xkg` 961B | `c1a9897517c63a294377ad9fcf6ebb851a519d9256f87840a5c61a425f46dfb9` |
| AB2b-W4a | input `tma_ab2b_w4a_d8k1n512.input.bin` 32768B | `379fd6984b1cd456082b03f483d5bb79c3cc880b9c11b74d3187ccb4de8db27c` |
| AB2b-W4a | expected `tma_ab2b_w4a_d8k1n512.expected.bin` 16384B | `66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2` |
| AB2b-W4a | meta `meta.json` 19287B | `3d7a8973ae4db770159d9dc0d382c22459e5b6c6d9116835bf76e1ce82835d43` |
| AB2b-W4a | `SHA256SUMS` 477B | `f462add70b102c1dfb7b7513fe9106500ed0d6f4294fb83202d41971e677d0be` |
| AB2b-W4a | out full（设备实测）16384B | `66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2` |

- Probe-A 复用 AB2a ELF（同 `7cca64e1…` SHA）[已验证，guard :7798 复用同一 ELF token]。
- AB2a 6 文件与 `evidence_ab2a_*` out.bin/result.json、B8 qa 证据 8 文件：本次只读 sha256 核对一致 [已验证]。
- Probe-A/B8 的产物目录当时记为主仓缺失（gitignored），SHA 仅来自笔记与 qa manifest，未对文件本体复测 [待核对]。**[Q91 校正 2026-12-29]**：两目录现已存在于主仓工作树（gitignored、未提交），文件本体 sha256 复测与上表全部一致 [已验证]（Probe-A `tma_probe_a/` 6 文件：ELF `7cca64e1…` 2672B、plan `7b4dcc32…` 997B、input `f01b6e9e…`、expected `7dcc5f80…`；B8 `ab2b_b8/` 6 文件与 §2 一致）。Probe-A 证据目录实际存在于 `artifacts/xmnpu/qa/tma_probe_a_evidence_20261228_202152/`（8 文件、out_full_sha256 `3a008b10…2400` 与 §1.2 一致）[Q92 校正 2026-12-29]；原笔记记录路径 `p2gemm_static/evidence_tma_probe_a_20261228_202152/` 为路径/命名有误，该路径确实缺失。
- W2/W3 产物与 W3 QA 证据在主仓存在；上表 W2/W3 SHA 由主仓产物文件 sha256sum + result.json 本地复核一致 [已验证]。R120 补：W4a 产物 6 文件与 QA 证据 8 文件在主仓存在，上表 W4a SHA 由主仓产物文件 sha256sum 复核一致 [已验证；result.json 的 out_full_sha256 与 out.bin 一致]。M8N 产物目录当时记为主仓缺失（gitignored），SHA 仅来自 guard 常量/笔记记录 [待核对]。**[Q91 校正 2026-12-29]**：M8N 产物目录 `ab2b_m8n/` 现已存在于主仓工作树（6 文件），expected.bin `6a421aa8…` 与设备 out.bin sha256 一致 [已验证]。

## 3. 已验证事实与禁止外推点

1. C 恒 box1、f10=0x1006（3-desc）[已验证：992 可定位样本，`notes/xmnpu-p2-tma-field-evidence.md`（159 行）]。禁止外推：f10 低字段≠box 行数（gather 反例 f10 固定 0x1a00e 而 P3[1] 1..128）。
2. B box8 仅在 AB2b-B8 dispatch=1 单窗验证 [已验证]。禁止外推：dispatch×B box8 组合（G3）[未验证]；B 行起始语义 d×box_rows 未证实（可能 OOB）[推断]。
3. f00/f10 bitfield/语义未解码 [已验证=未解码：`tools/xmnpu_isa.py:236-237` 仅 ISA 分类；`tools/xmnpu_asm.py` 无解码器]。禁止把固定值当语义。
4. C box>1 3-desc 无样本（C8 负证据）[已验证=负结果]。禁止假设 C box8 的 f10 取值（不能假设 0x1006 或 0x100c）[未验证]。
5. 8 节点×dispatch1：设计建议（`beam_ab2b_m8k8_design` 笔记 100 行，基线 b107fd2）已实现为 AB2b-M8N 并真机单窗 PASS（§1.5，ts `20261229_004200`，16384B bit-exact）[Q91 校正；已验证=单窗]。但仍为受控单窗探针、非生产/未泛化，禁止写入验收（Gate M2 未达成）。
6. AB2a word8=load-config `0x60209f2000002101` 非字面 d44（d44@12/75，lead 已裁决保留 DemoAdd 前缀）[已验证]。
7. 输入构造：AB2a seed 未记 [待核对]；AB2b-B8 seed 20261230、A[0,k]=2^k、B[k,i]=(k+1)*B0[i]（各行互异，错行可检）[已验证，笔记 §2]。

## 4. 下一步合同/验收清单（不实现，仅检查项）

### 4.1 AB2b-M8N（8 节点×dispatch1）合同检查项
- 新模板名 `tma_probe_ab2b_m8k8_f32`/`..._plan`（不复用/修改旧合同）[设计建议]。
- 新 ELF/plan exact SHA 入 guard（REVIEWED_P1 + BASELINE_PLAN）；旧合同（AB2a/Probe-A/B8）不变。
- 8 节点结构：A subbuf `ab+d*2048`、C subbuf `c+d*2048`、B subbuf 共享 `ab+16384`（8 份 ELF 复用同一 B box8 SHA）。
- oracle：A[d,k]=2^(d+k) 使行置换可检；C 16384B 全 8 行比较。
- waived=18 同 body、不扩大；--no-waiver 仍 FAIL 18。
- 全部字段为已验证字段（box1/dispatch=1/K=1 或已验证 K），避免 dispatch×B 交互（G3）。
- [Q91 状态] 上述检查项已由 AB2b-M8N 单窗实现并验证（§1.5）：合同名 `tma_probe_ab2b_m8k8_f32`/`_plan`、waived=18、`--no-waiver` FAIL 18、16384B 全行比较均符合；本节保留为设计记录。

### 4.2 W2（B box8 + dispatch=2，K=1）设计前需确认
- B 行起始语义（d×box_rows 是否 OOB）[未验证]；dispatch=2 时 B 窗口/行映射 [未验证]。
- box8 的 f10 取值在 dispatch=2 下是否仍 0x10 [未验证]。
- 窗口重叠检查：B [0x8000,0xC000) 与 C [0x4000,0x4800) 不重叠，但 dispatch=2 的 C 写出行偏移需先离线验证 [推断]。
- 单变量隔离原则：W2 先行，澄清前不把 dispatch=8×B box8 作为单节点合同。
- [Q91 状态] W2 已执行（单窗 FAIL，§1.6）：row1=`3*B1` 负语义与 W3 H1（`both_shift_plus1`）已部分回答本节问题；B 行起始语义/窗口大小语义仍未解（见 §5/§8）。

### 4.3 每次单窗必备
- boot_id 钉扎（runner `SD.EXPECTED_BOOT_ID`，`xmnpu_p2_tma_probe_ab2b_run.py:456`）；health_before/after；`.devlock` 串行持锁；timeout；cleanup rc 记录；证据目录落盘（guard_summary/health/run 脚本/runner.txt/out.bin/result.json/sha256sums.txt）。

## 5. 证据缺口与不可写进验收的边界

- 不构成 M2/性能/生产可用：AB2b-M8N 单窗 PASS、AB2b-W2 单窗 compare FAIL、AB2b-W3 单窗 PASS（非线性哨兵）、AB2b-W4a 单窗 PASS（H1 全 8 行，ts `20261229_031000`）均为受控单窗事实；Gate M2 未达成、v1.0 验收 3 PARTIAL（`notes/xmnpu-p2-tma-production-gap.md`，92 行，R117 已入主仓）。
- [Q91 追加] 现行安全状态：P0-B/W4b-lite **设备窗未批准**（Q90 复核后等待 beam 重排/lead 批准）；历史上 W3/W4a 已按单窗纪律完成并清理；W4b-full 不建议；C8/C box>1 仍 blocked。详见 §8。
- AB2b-W2 FAIL 语义发现：dispatch=2 × B box8 下 row0=`2*B0` 精确、row1=`3*B1`（= `6*B0`）而非 `3*B0`，rows2..7 全零；说明 dispatch 在该几何下对行施加偏移/选择，**不能**假设“多 block 复用同一 B row0”。不得写成 PASS，不得外推为通用 GEMM 结论。
- AB2b-W3 PASS（H1）语义收敛：在同一 W2 ELF/几何下，非线性哨兵确认 row0/row1 为 `both_shift_plus1`（A/B/C 均 +1 行，`(L,R)=(4,3)`）；它消解 W2 线性碰撞，但**不**外推 rows2..7、其它几何/dispatch、f00/f10 真语义或通用 GEMM/生产路径。
- MiMo 分析不属于 xmnpu 验收（R117 仅清理其笔记行尾空白）。
- 缺口 G1-G8：G1 f00/f10 语义（高）、G2 窗口/地址边界（中）、G3 dispatch×box 组合（中高）、G4 C 多行输出（高）、G5 guard/waiver 边界（中）、G6 性能/稳定性（中）、G7 AINR/独立复现（高）、G8 文档/SDK 入册（中）。
- G5 具体：waiver 文本 "device NOT RUN"（guard reviewed P1 描述）写于设备执行前未更新 [已验证]；M8N/W2/W3 笔记与 guard_summary 文案仍有 “device NOT RUN” 残留，但合同 SHA 未变，结果以证据 result.json 为准。
- AINR 设备样本（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/device_samples_20261228/`）无 plan/几何配对真值，不构成 B box8 证据 [已验证=不构成]。

## 5.1 2026-12-29 lead 锁内 runner 版本确认（Q43/Q45 G1）

- 测量时间：2026-12-29 01:06:37（Asia/Shanghai），由 lead 在 `.devlock`（fd0，flock）持锁内执行，只读核对。
- 设备/环境：`uid=0(root) context=u:r:ksu:s0`；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`（与 AB2a/Probe-A/AB2b-B8/M8N/W2 同一 boot）。
- 设备 runner：`/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` sha256=`6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`，size=179896B。
- 历史对照：旧笔记 `notes/xmnpu-guard-review-v5safe.md`（2026-12-23）记录的设备 runner SHA 为 `ae37d85a25451da5f0402de60924704c6a87a801406438cdb72b232cf757c2fa`（171072B）——**已被当前设备版本覆盖**（不同文件，非同一二进制）。
- 解释：本次 M8N/W2/W3 单窗使用的远端 runner 版本已由本次锁内实测确认（6cccfb7a…/179896B）。Q43/Q45/Q48 中“代码级 G1 缺口仍在”的判断保持不变：runner 脚本仍不在执行前校验远端二进制 SHA/存在性（缺失时会误归因、异版时会用未验证二进制）；本次仅补充“本次单窗实际 runner 版本已确认”这一事实，不代表 G1 已修复。

## 6. 本次核对状态

- 已核对：AB2a 6 产物 + evidence_ab2a 8 文件 sha256；qa/ab2b_b8 证据 8 文件 sha 与 manifest 一致；guard 合同名/SHA/waiver 常量（主仓行号 :7758/:7798/:7835/:7841/:860/:1751-1758）；`git merge-base --is-ancestor b107fd2 cf7dcee` 成立；`artifacts/` 整体 gitignore（`.gitignore:5`）。
- 未核对：Probe-A/B8 产物文件本体（主仓缺失，无法复测）——**[Q92 注]**：此条已被 §8.1 复测取代（两目录现已存在、SHA 一致）；设备结果未复测（离线约束）；AINR 样本目录未读取。
- 发现的不一致：B8 笔记 §9 "证据落盘"重复两遍，且声称 artifact 内含 `notes/` 子目录，但主仓 qa 证据目录无 notes/ [待核对]。

## 7. R121 补记（2026-12-29）：W4b 决策与 Q55 字段结论

- **W4b（单节点 dispatch=8+K=8）设计结论（离线，未上机）**：**不建议 W4b-full**。H1 下 block d 消费 B 行 d..d+7，d≥1 即越 8 行 B tensor（d=7 读 14336B 超），当前无安全 oracle；建议 **M8N 生产化**（8 节点×dispatch=1×K=8，16384/16384 bit-exact）泛化为 K-loop+C box1；**W4b-lite**（dispatch=2+K=2，B 行 d..d+1，d=1 行 1..2 在界内）仅可选机制探针，需新 K=2 ELF/合同与 lead 单独批准，不阻塞生产。笔记：`notes/xmnpu-p2-ab2b-w4b-design.md`。
- **Q55 字段结论（离线证据整理）**：B box8 f00=0x10 已被设备验证（与 box1 相同：B0=0x00000010，P3[1]=0x00100000）；f00/f10 低字段不是 box 行数编码，行数由 plan P3[1] 承载；f00/f10 语义未解码；C box>1/C_SETUP 零样本（2-desc C_SETUP 不可照搬）；dispatch 行偏移=box 起点行=blockIdx 单位步长（c29 先验+W3+W4a 支持，泛化未证）；H0 已否证，H1（高位编码角色/家族）中低置信、H2 低置信猜测、H3（d200* 窗口字低32位=窗口基址，上16位角色常量）中置信；生产默认 M8N。笔记：`notes/xmnpu-p2-tma-field-hypotheses.md`。
- **W4a Q53-P2 修复**：runner exit 91/92/93 前置失败回显 `RUNNER_RC` 并区分标签（91→`failed_at=lock`、93→`precheck`、无 RUNNER_RC 且无 LOCK_ACQUIRED→lock；94/95 仍 `remote_runner_sha`；124 超时仍 `runner`/`oob_hang`）；删 `VALID_OUTPUT_BYTES` 与 `classify_output(short_ok)` 死参数；W4a 测试 34→46。合同/SHA/waiver 不变。验证：W4a 46/46、W3 30/30、W2 18/18、M8N 16/16、guard 214/214、AB2a 269/269、QA 26/26；生成器 `--check` PASS strict waived=11 且内部 `--no-waiver` FAIL 11；旧合同 waiver 未回归；6 SHA 未变。笔记：`notes/xmnpu-p2-ab2b-w4a-p2fix.md`。
- **边界**：W4b-lite 需新 K=2 ELF/合同与 lead 单独批准；W4b-full 不建议；生产默认 M8N；W4a 仅单窗受控探针，非生产；不改验收判定；本轮未触设备/未 push。详见 `notes/xmnpu-toolchain-status.md` §175 与 `notes/xmnpu-p3-sdk-sync-20261229-r121.md`。

## 8. Q91 核对补记（2026-12-29 10:50 基线，只读离线）

> 本节为 Q91 任务（分支 `qwen/p2-ab2b-ledger-update`，基线 `b79b873`/R131）核对补记：只核对并保守校正/追加，不触设备、不改代码/工具/其他笔记、不 push。区分四态：**已真机**（有落盘证据）/ **离线待集成**（分支提交未入 main、未上机、未批准）/ **建议**（设计结论）/ **未解**（语义/几何未解码）。

### 8.1 已真机事实复核（均 [已验证]，落盘证据核对）

- 证据目录（主仓 `artifacts/xmnpu/qa/`，全部存在）：`ab2b_b8_evidence_20261228_225426/`（8 文件）、`ab2b_m8n_evidence_20261229_004200/`（8 文件）、`ab2b_w2_evidence_20261229_011000/`（9 文件，含 FROZEN.json）、`ab2b_w3_evidence_20261229_020500/`（8 文件）、`ab2b_w4a_evidence_20261229_031000/`（8 文件）。
- 产物目录（主仓 `artifacts/xmnpu/p2gemm_static/`，均在磁盘存在、gitignored 未提交）：`ab2b_b8/`、`ab2b_m8n/`、`ab2b_w2/`、`ab2b_w3/`、`ab2b_w4a/`（各 6 文件）及 `ab2b_w4b_lite/`（6 文件，离线产物，见 8.2）。
- 关键 SHA 复测一致：M8N out.bin `6a421aa8…`==expected（16384B bit-exact）；W3 out full `a4d6b2c1…`；W4a out full `66878cb4…`==expected；W2 out full `61b974a5…`、out[0:4096] `be5f395d…`≠expected `ecb21665…`（FAIL 负语义，row0 `589d7245…`/row1 `43e7765b…`）；B8 out.bin `0fac0d4a…13af`。
- Probe-A 产物目录 `tma_probe_a/` 存在（6 文件，SHA 与 §2 表一致：ELF `7cca64e1…` 2672B、plan `7b4dcc32…` 997B、input `f01b6e9e…`、expected `7dcc5f80…`）；证据目录实际存在于 `artifacts/xmnpu/qa/tma_probe_a_evidence_20261228_202152/`（8 文件、out_full_sha256 `3a008b10…2400` 与 §1.2 一致）——原笔记记录路径/命名有误，“仍缺失”判断不成立 [Q92 校正 2026-12-29]。
- §2 表 4 处 size 笔误已校正（W2 ELF 2048→2656B、W2 plan 1193→888B、W3 ELF 2048→2656B、W3 plan 1193→943B）；对应 SHA 不变且与落盘文件一致（内容相同→size 必相同，判为 size 记录错误）。
- §3 第 5 条已校正：“8 节点×dispatch1 设计建议”已实现为 AB2b-M8N 并真机单窗 PASS（§1.5）；仍为受控单窗探针、非生产，禁止写入验收。
- R118/R119/R120 批次笔记（b8/m8n/w2/w3/w4a/c8 等）文件存在性已在 main `b79b873` notes/ 核实（经 cherry-pick 副本；原分支提交哈希 `d199798`/`c734920`/`f8c9771`/`fd9a73b`/`e8d6391` 等非 main 祖先）。
- 注意（发现但未改）：§6 guard 合同行号（:7758/:7798/:7835/:7841/:860/:1751-1758）为 Q42 时代记录，本轮未逐行复核（guard 后续有多次变更）。

### 8.2 离线实现/待集成（分支提交未入 main；**未上机、未设备批准**）

- **Q88** `505f8d7`（分支 `qwen/p2-tma-vendor-decode`）：笔记 `notes/xmnpu-p2-tma-vendor-decode.md`（厂商 NPU 运行时库静态逆向 TMA 描述符 f00/f10/窗口字/C_SETUP 解码）；未入 main。
- **Q89** `ea5fb7c`（分支 `qwen/p2-tma-vendor-function-decode`）：笔记 `notes/xmnpu-p2-tma-vendor-function-decode.md`（79 行；MIBoxTmaLsArgs 布局 libxnumd Init@0x85fbc 直证、窗口字低32=基址修正 Q88 4×缩放、f10 bits3:1=setup 模式 3=3-desc/6=2-desc、C box>1 静态不可见）；未入 main。
- **Q90** `2be7ad2`（分支 `qwen/p2-tma-vendor-decode-review`）：笔记 `notes/xmnpu-p2-tma-vendor-decode-review.md`（30 行，Q89 独立复核）；未入 main。关键结论：窗口字低32=基址由 [推断,强] 降级为 **[待证/推断]**；f10 bits3:1 同意 [推断]（非代码直证）；MIBoxTmaLsArgs 布局同意＋D 字段精度修正；**P0-B 风险重述**：基址口径下 C box2（0x1000）＞窗 size（0x800）溢出风险升高，**不完全支持按当前 P0-B 执行单窗**，建议先 P0-A/P0-D 设备探针确认窗口语义与 size 再定 P0-B/P0-C；残余不确定性：窗 lo32 基址 vs 大小语义、[obj+0x128] 末跳目标、f10 bits[3:1] mode、模板 blob 位置/C box>1 patch、规划器代码定位、D 字段有效域、0x647d24 函数归属。
- **P0-B**（C box2 plan-only）`e6aa867`（分支 `ds/p2-ab2b-p0b-cbox2`）＋评审 `a3bae01`（分支 `beam/p2-ab2b-p0b-review`）：离线实现 38 tests OK，guard strict PASS waived=18（2×ISA_CTRL+16×ISA_SYNC），`--no-waiver` FAIL 18；ELF 复用 B8 `2c789098…` 3168B、plan 1072B `610d21f8…`、input `b1e6cee6…`；**未上机、未执行单窗**。评审为有条件批准（仅 Q90 完成且 lead 明确批准后）；Q90 后不完全支持 → **单窗暂缓/需重排**。P0-B 无独立落盘产物目录（ELF/input/expected 复用 B8，plan `610d21f8…` 未见落盘）。
- **W4b-lite**（dispatch=2、K=2、B box2）`97b3b39`（分支 `ds/p2-ab2b-w4b-lite`）＋评审 `0566b9d`（分支 `beam/p2-ab2b-w4b-lite-review`）：离线实现 39 tests OK，新 ELF `9bda4e7d…` 2696B、plan `258df66f…` 1012B、input `ed132985…` 32768B、expected `a3521e7e…` 4096B，guard waived=12（2×d4c/06+10×d60），`--no-waiver` FAIL 12；**device NOT RUN、device_verified=false、未上机**。评审为有条件批准；Q90 软门：Q90 返回前不 device-run；窗口 A [0,0x800)、C [0x4000,0x4800)、B [0x8000,0x9000)；评审判 H1 下 kernel 仅读 0x8000/0x8800 不触 0x9000+，但 **Q90 后需复核窗大小语义**（若 H1 d=1 行2 起点 0x9000 在窗 [0x8000,0x9000) 外，需重评 OOB）。离线产物落盘：`artifacts/xmnpu/p2gemm_static/ab2b_w4b_lite/`（6 文件，gitignored 未提交）。
- **Q55** `4be3a1f`（分支 `qwen/p2-tma-field-hypotheses`）：笔记 `notes/xmnpu-p2-tma-field-hypotheses.md` **已在 main b79b873**（内容与 `e85869f` 版本相同）；其字段结论已记于 §7。
- **Q90 后 beam 重排** `e6723d7`（设计包 +104 行）/ `43c3cb8`（实现级补丁规格 +17 行）：Q90 后安全重排——P0-B 与原 P0-D 有条件批准撤回/改为暂缓（仅离线工件保留、不得 --run）；修订顺序 P0-A V1→V3→V2 → P0-D-safe（B box8 窗 [0x8000,0xC000)、plan SHA 必新）→ 窗语义确定后再评 P0-B/P0-C；**未入 main、Q90 后 P0-B/原 P0-D 设备窗暂缓**。

### 8.3 设备状态与未解项（现行）

- **C8/C box>1 仍 blocked**（§1.4：3-desc C_SETUP 恒 23 词、f10=0x1006、C 恒 box1；无样本）。
- **W4b-full 不建议**（§7：H1 下 block d 消费 B 行 d..d+7，d≥1 越 8 行 B tensor，无安全 oracle）。
- **P0-B/W4b-lite 设备窗未批准**（Q90 后 beam 重排已存在 `e6723d7`/`43c3cb8`，等待 lead 批准）；历史上 W3/W4a 已按单窗纪律完成并清理。
- **f00/f10 精确语义未解**；**B 窗低32=基址 [待证/推断]**（Q90 降级）；dispatch 泛化、K>8、FMA、模板 blob 位置、规划器代码定位、C box>1 patch（内核模板层）均未解（Q90 残余不确定性＋§3/§5）。

### 8.4 Route A 参考（GEMM 路线，非 AB2b 探针，本台账仅引用不入验收）

- `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/`（22 文件）单窗 PASS：M=4/K=256/N=128 f16，result.json ok=True，vs_f32_reference max_abs=0.0013637542724609375≈1.363754e-3（atol/rtol=0.02），runner sha verified `6cccfb7a…`（179896B，同 §5.1），finished_at 2026-12-29T05:20:24+0800。OC>64 场景（N=128）。

### 8.5 建议的下一证据缺口（供 beam/lead 重排参考）

1. **窗口字低32=基址 vs 大小语义**（Q90 降级 [待证/推断]）——建议先 P0-A/P0-D 设备探针确认窗口语义与 size，再定 P0-B/P0-C（Q90 总评）；此为 P0-B/W4b-lite 单窗的前提。
2. **P0-B 单窗暂缓**（基址口径下 C box2 0x1000＞窗 0x800 溢出风险），需窗语义确认后重排；plan-only 不宜作安全默认。
3. **W4b-lite 需复核窗大小语义**（B 窗 [0x8000,0x9000)、H1 d=1 行2 起点 0x9000）与 Q90 软门。~~建议顺序 P0-B→P0-D~~ **[Q92 校正 2026-12-29]**：原建议出自 Q90 前 W4b-lite 评审 `0566b9d`，已被 Q90 后 beam 重排 `e6723d7`/`43c3cb8` 取代（P0-B 与原 P0-D 有条件批准撤回/改为暂缓，仅离线工件保留、不得 --run）；修订顺序：先 P0-A V1→V3→V2（几何/窗不变）→ P0-D-safe（B box8 窗 [0x8000,0xC000)、plan SHA 必新）→ 若窗语义仍不定则运行时只读 dump/厂商文档（需授权）→ 窗语义确定后再评 P0-B/P0-C；P0-B 需重新评审后方可 device-run。
4. **C8/C box>1 仍 blocked**（无样本、C_SETUP 恒 23 词/f10=0x1006）；模板 blob 位置/C box>1 patch 属内核模板层，两库静态不可证。
5. **f00/f10 精确语义、dispatch 泛化、K>8、FMA**（Q90 残余不确定性＋§3 禁止外推点）。
6. **G1 runner 代码级缺口**（runner 脚本不在执行前校验远端二进制 SHA/存在性）——W4a 已加锁内 SHA 门（fail-closed 94/95），但 runner 脚本本身未修；Route A 已用锁内 sha_verified=true。
7. **G7 AINR/独立复现**仍无 plan/几何配对真值，不构成 B box8 证据（§5）。

_最后更新：2026-12-29（Q91 核对补记 §8：已真机事实复核、离线/待集成条目（Q88/Q89/Q90/P0-B/W4b-lite/Q55）、设备状态与未解项、Route A 参考、下一证据缺口建议；§2 四处 size 笔误与 §1.3/§2/§3 五处过期记录校正；基线 main b79b873/R131）。历史：R121 补记 W4a Q53-P2 修复、W4b 决策与 Q55 字段结论（基线 main c45838b）。_
