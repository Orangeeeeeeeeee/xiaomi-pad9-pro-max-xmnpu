# AB2b 探针证据台账（xmnpu P2 TMA 探针链）

> 状态：整理稿（供 lead/集成与最终报告引用）。基线：主仓 `cf7dcee`（含 R117）；分支 `qwen/p2-ab2b-ledger`。
> Q91 更新（2026-12-29）：基线主仓 `b79b873`（R131）；分支 `qwen/p2-ab2b-ledger-update`；本轮为只读离线核对＋保守校正/追加（详见 §8），不触设备、不改代码/工具、不 push。
> Q96 更新（2026-12-29）：基线主仓 `82d8120`（R133，含 Q90/Q91/Q92 台账修正）；分支 `qwen/p2-ab2b-ledger-refresh-v2`；本轮纳入 P0-D-safe 单窗 PASS（lead 已复核并归档，§1.9/§9.1）、P0-A V1 单窗 FAIL（fail-closed FROZEN，§1.10/§9.1）、Q95 窗口表解析静态逆向（§9.4）、Q93/Q94/beam 安全复审与 ds `891500d` 修复（§9.2）、现行窗口状态（§9.3）；只读离线，不触设备、不改代码/工具/其它笔记、不 push。新增证据源均在功能分支、未入 main（逐一 `git merge-base --is-ancestor` 核验）；唯 P0-D-safe 与 P0-A V1 证据归档在主仓（lead 归档）。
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

### 1.9 AB2b-P0-D-safe（B box8 + dispatch=2，K=2）[已验证=单窗 PASS（lead 已复核并归档）]

- 目的/内容：B box8 窗 [0x8000,0xC000)、dispatch=2、K=2 单节点；ELF 复用 W4b-lite `9bda4e7d…` 2696B（word[48] B 窗基址 0x8000 不变、body movi_v 不变）；plan 新 `b1ac99de…` 1117B（仅 B TMA P3 box `512,2,1`→`512,8,1`，A/C 不变 + marker `P2-AB2b-P0D-B8`）；input `ed132985…` 32768B、expected `a3521e7e…` 4096B（rows0,1）复用 W4b-lite；比较 out[0:4096]（row0+row1），rows2..7 未定义/不比较。
- 日期/来源：2026-12-29；结果笔记分支 `ds/p2-ab2b-p0a-p0d` commit `2e83137`（**未入 main、待集成**）：`notes/xmnpu-p2-ab2b-p0d-b8-device-result.md`（34 行）；**lead 已复核并归档证据**至主仓 `artifacts/xmnpu/qa/ab2b_p0d_evidence_20261229_120000/`（8 文件，存在已核验）。
- 已验证字段：单窗 PASS（exit=0，attempts=1，retry=false，variant_switch=false，无 FROZEN）；out 16384B full sha `99208cc8…e436`；out[0:4096] sha `a3521e7e…5eba` 与 expected 逐字节一致（match=true、output_size_ok=true、classification=h1_exact）；row0 sha `c208da86…5e0d` 与 expected row0 一致；rows2..7（undefined_rows）全 `+0.0f`（每行 sha `e5a00aa9…3ad`）；Path C/ULP 诊断（仅诊断）：finite=true、max_abs=0.0、严格 ULP max=0/>1=0/>2=0；boot_id `26dedf3e…` before==after；health before/after ok、uid=0(root)/ksu、transition_problems=[]；cleanup ok（仅清理本轮远端目录）。
- 未验证字段：rows2..7 语义；f00/f10 真语义；硬件窗口 size 上限；K>2/其它几何/其它 dispatch 组合；通用 GEMM/生产路径；独立 AINR 复现。
- 设备单窗：PASS 2026-12-29（ts `20261229_120000`，本地执行 11:59:33–11:59:35）；elapsed_s=0.138、instantiate 0.317ms、launch avg 1.053ms；runner 锁内 SHA verified `6cccfb7a…986`（179896B，RUNNER_SHA_VERIFIED=1）；无重试/无变体切换。**单窗 PASS，仅此一次**。
- Guard：strict PASS waived=12（继承 W4b ELF 12 项 policy finding），`--no-waiver` FAIL errors=12；新 `PLAN_AB2B_P0D_B8_*` 不可豁免错误码；旧合同不变（B8 waived=18、W4b-lite waived=12）。
- 证据落盘：lead 已归档至主仓 `artifacts/xmnpu/qa/ab2b_p0d_evidence_20261229_120000/`（8 文件：result.json/out.bin/runner.txt/health_before.json/health_after.json/guard_summary.txt/run_tma_probe_ab2b_p0d_b8.sh/sha256sums.txt；manifest 覆盖 13 项含 6 产物 ELF/plan/input/expected/meta/SHA256SUMS）。原证据目录为执行时 worktree 路径（`.worktrees/ds_ab2b_p0a_p0d/artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0d_b8_20261229_120000`）；主仓副本路径以本目录为准。
- 边界：仅一次单窗、单形状/单 kernel；P0-A V1 已跑（FAIL，§1.10）、V3 未跑、V2 deferred；P0-B/原 W4b-lite 设备窗暂缓；TMA 窗口语义仍待 Q95/权威证据（§9.4）；M2 未达成、验收口径/判定不变；不宣称生产化。

### 1.10 AB2b-P0-A V1（word 49 单字编辑，B f00 低32）[已验证=单窗 FAIL（fail-closed 负证据）]

- 目的/内容：P0-A V1 为单字 ELF 编辑（word 49，result.json 字段标签 'B f00 (bits17:16 etc. role/type encoding)'；old `0xf000000000000010`→new `0xf00000000001b010`，即 B f00 低32 `0x10`→`0x1b010`）；新 ELF `probe_ProbeAb2bB8M8K8N512F32_71789d7c80.elf` 3168B sha `71789d7c…`、新 plan `tma_ab2b_p0a_v1_m8k8n512.xkg` sha `20c0c45d…`（marker `P2-AB2b-P0A-V1`、合同 `tma_probe_ab2b_p0a_v1_f32`/`_plan`）；几何/input/expected 复用 B8（input `b1e6cee6…` 32768B、expected `0f858de6…` row0 2048B）；比较 out[0:2048]（row0），rows1..7 期望零/未写。
- 日期/来源：2026-12-29；ts `20261229_120500`；lead 批准唯一单窗；证据主仓 `artifacts/xmnpu/qa/ab2b_p0a_v1_evidence_20261229_120500/`（9 文件，含 FROZEN.json）。P0-A 工具/合同在分支 `ds/p2-ab2b-p0a-p0d`（修复 `891500d`），**未入 main**。
- 已验证字段（负语义）：单窗 **FAIL**（exit1，failed_at=compare，classification=garbage_or_nan）；attempts=1、retry=false、variant_switch=false；out 16384B full sha `76709ec8…`；row0（out[0:2048]）sha `87cf8dd7…` != expected `0f858de6…`；row0 nan=20/inf=5/nonzero=512/all_zero=false；rows1..7 全零（rows1_7_zero=True，sha `e5a00aa9…` 零行）；output_size_ok=True（full C buffer 16384B）；FROZEN.json 生成（sha `c5eb038d…`）。**这是 fail-closed 负结果，不得写成 PASS。**
- runner/健康/清理：runner adb_rc=0/rc=0、lock_acquired=True、remote_runner_sha_verified=True（`6cccfb7a…` 179896B）、elapsed 0.147s；boot_id `26dedf3e…` 未变；health before/after ok；cleanup ok/rc=0/remote_gone=True/verify_status=REMOTE_GONE。
- 未验证字段：f00 全语义（仅单字单点编辑）；rows1..7 语义；V3/V2 未执行；泛化。
- Guard：合同 `tma_probe_ab2b_p0a_v1_f32`/`_plan`；per-variant 新 ELF/plan SHA 绑定（`891500d`，不再复用 B8 plan SHA `97540bcb…`）；旧合同不变。
- 边界：单窗、单形状/单字编辑；V3 未执行（暂不批准；beam 2fad531/bc9ab5e 复审建议；lead 批准仍需）；V2 deferred；P0-B/原 W4b-lite 仍暂缓；**不外推为 f00 全语义或通用 GEMM 结论**。

### 1.11 AB2b-P0-B2'（C box2, W4b-lite K=2/dispatch=2）[已验证=单窗 FAIL（box2_spill，fail-closed FROZEN）]

- 目的/内容：P0-B2' 单窗（C box2 plan-only；C TMA p1/p3[1]=2，C window 仍 `[0x4000,0x4800)` 未改）+ W4b-lite K=2/dispatch=2 ELF（复用 `9bda4e7d…`）；比较 out[0:4096]（row0+row1），rows2..7 undefined。C_SETUP/f10 仍 stock `0x1006`（3-desc, bits3:1=3，未改）。
- 日期/来源：2026-12-29 ts `20261229_163747`（started 16:37:47 +0800, finished 16:37:48）；主仓证据 `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0b2_20261229_163747/`；产物 `artifacts/xmnpu/p2gemm_static/ab2b_p0b2/`；离线分析 `notes/xmnpu-p2-ab2b-p0b2-result-analysis.md`（183d8b6）；Q113-Q117 复核/补测已归并（`notes/xmnpu-p2-ab2b-p0b2-review.md`/literal-audit/review-soft/test-review.md）。
- 已验证字段（负结果）：单窗 **FAIL**（exit 由 compare 失败触发；ok=false、match=false、failed_at=compare）；attempts=1、retry=false、variant_switch=false、FROZEN；`classification=box2_spill`、`box2_effect=spill`、`cbox2_proven=false`、`production_ready=false`；runner rc=0/adb_rc=0/elapsed 0.12s/lock_acquired=true/remote_runner_sha_verified=true（`6cccfb7a…`）；boot_id `26dedf3e…` before==after；health/transition/cleanup ok；out 16384B full sha `f943bff0…`，out[0:4096] sha==expected `a3521e7e…`（rows0..1 H1 exact，NaN=0/Inf=0）；changed_vs_0x55=6122；row2 spill_byte（2042/2048 改变，6 字节仍 0x55，nan=1@lane117 `0x7f95b39a`，inf=0，lane0=-86545296.0，lane1=-0.17701339721679688，row_hypotheses=[]，sha `df8999cd…`）；rows3..7 全 0x55 sentinel（sha `9226615d…`）。
- 未验证字段：C box2 正确写入语义（未证）；C_SETUP/f10 box>1 支持；窗口 size 上限；row2 垃圾来源（未初始化寄存器/内存等，推断）；泛化。
- Guard/合同：P0-B2 产物 pin/guard 合同沿用 P0-B2 落盘工件（plan `fc939bff…`/meta `f79096e7…`/expected `a3521e7e…`/ELF 复用 `9bda4e7d…`）；guard strict PASS waived=12（W4b-lite 既有）；旧合同不变。
- 边界：**非 C box2 已证、非生产 PASS**；仅观察到 row2 额外 spill 写（box2_spill），rows0..1 H1 仍成立但不能外推 C box2 正确；`no_extra_write` 不能证明 C box2；C 声明窗 `[0x4000,0x4800)` 被超（declared_window_overrun_bytes=6144）但 C 分配 `[0x4000,0x8000)` 内、B `[0x8000,0xC000)` 未触碰（几何安全、窗口 size 上限未证）；不重试同窗；后续离线解码 C_SETUP/f10 后再议新 ELF/单窗（需新 ELF/guard 登记、lead 批准、持锁 timeout、单窗）。
- Q119–Q121 离线补证（主机只读，未触设备/未改代码；Q119 `notes/xmnpu-p2-csetup-dump-design.md`，Q120 Phase 0 `notes/xmnpu-p2-ab2b-descriptor-diff.md`）：真 f10C 在 ELF 偏移 1232（kernel 词106=`0xf100000000001006`，lo16=0x1006），winC 在偏移 1224/词105=`0xd2001f0100004000`（lo32=0x4000）；偏移 520（kernel 词17 config 字，`0xd001af2300001006`，低32 巧合 0x1006）不是 f10 [已验证，L2 静态]。f10 bits3:1=3/6/7 语义仍 suggested；.text 无消费点；三探针（W4b-lite/P0-D(`ab2b_p0d_b8`)/P0-B2'）C_SETUP/winC 一致；无 C box>1 权威模板 [未验证]。host 侧 `build_tma_desc` 64B 描述符离线复刻 diff：两对 C box1→box2（`ab2b_b8` vs `ab2b_p0b_cbox2`；`ab2b_p0d_b8` vs `ab2b_p0b2`）仅 C 的 p1[1]/p3[1] 低字节 0x0a/0x1c/0x24 由 1→2，A/B 描述符不变；VA 恒定；dispatch 不在 64B blob；f10C/winC 为 ELF 静态字；描述符问题闭合（Q120/Q121）[已验证，L2 静态]。`ab2b_w4b_lite` 与 `ab2b_p0b2` 非干净配对（B p3[1]=2 vs 8）；干净对2 用 `ab2b_p0d_b8` vs `ab2b_p0b2`。边界不变：C box2 正确性、f10 位语义、窗口 size、row2 oracle、G3 写行映射仍未证；row2 为未初始化垃圾 [推断]；box2_spill 仅观测额外写；不重试同窗；不得用 no_extra_write 证 C box2。
- Q122 离线补充（主机只读，未触设备/未改代码；`notes/xmnpu-p2-ab2b-alt-paths.md`）：M8N（8 节点×dispatch1×K8×C box1×共享 B box8）已设备 PASS 16384/16384 bit-exact，M8N 无需 C box2；C box1+dispatch4 仅 G3/G2 机制探针（非 M8N 替代、非验证 C box1 本身），dispatch8/多轮因 B 行8 越界不安全；Phase1 对 M8N 价值低；C box2 正确性仍未证、不重试。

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
| AB2b-P0-B2' | ELF（复用 W4b-lite）`probe_ProbeAb2bW4bLiteD2K2N512F32_9bda4e7d3d.elf` 2696B [P0-B2 单窗] | `9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40` |
| AB2b-P0-B2' | plan `tma_ab2b_p0b2_d2k2n512.xkg` [P0-B2 单窗] | `fc939bffefeea17c94bd9cab8eafe0d169cfe3010e2ed6eeb6c35edadfec553d` |
| AB2b-P0-B2' | input `tma_ab2b_p0b2_d2k2n512.input.bin` 32768B [P0-B2 单窗] | `ed13298534e49ca7734f94bb4524255bf89ac5a9f4cebc79cdd3e341119fcb4f` |
| AB2b-P0-B2' | expected `tma_ab2b_p0b2_d2k2n512.expected.bin` 4096B [P0-B2 单窗] | `a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba` |
| AB2b-P0-B2' | meta `meta.json` [P0-B2 单窗] | `f79096e7c169939276bc897ed664db85616a4c5b3cfff79b7bb603e1002ecb4e` |
| AB2b-P0-B2' | SHA256SUMS [P0-B2 单窗] | `398f3522fbd8973d658cd460cfe61e02fac0ca57d938d72d3a7c1fd7aada9ccb` |
| AB2b-P0-B2' | out full（设备实测，box2_spill FAIL）16384B [P0-B2 单窗] | `f943bff00078e3560c18487984d866d125a51bffe158fe4b6c53f9c2a6d108bc` |
| AB2b-P0-B2' | out[0:4096]（rows0..1 H1 exact==expected，compare 仍 FAIL 因 row2 spill）[P0-B2 单窗] | `a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba` |
| AB2b-P0-D-safe | ELF（复用 W4b-lite）`probe_ProbeAb2bW4bLiteD2K2N512F32_9bda4e7d3d.elf` 2696B [Q96 新增] | `9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40` |
| AB2b-P0-D-safe | plan `tma_ab2b_p0d_b8_d2k2n512.xkg` 1117B [Q96 新增] | `b1ac99dee0e07c891909b0a6a1599f97c54684dc89df971118714caeacec3d20` |
| AB2b-P0-D-safe | input `tma_ab2b_p0d_b8_d2k2n512.input.bin` 32768B（复用 W4b-lite）[Q96 新增] | `ed13298534e49ca7734f94bb4524255bf89ac5a9f4cebc79cdd3e341119fcb4f` |
| AB2b-P0-D-safe | expected `tma_ab2b_p0d_b8_d2k2n512.expected.bin` 4096B（复用 W4b-lite）[Q96 新增] | `a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba` |
| AB2b-P0-D-safe | out full（设备实测，PASS）16384B [Q96 新增] | `99208cc8f0248687b2f84fa9c3daeb5aa933aa90b3e3a99e737ee0def7f9e436` |
| AB2b-P0-D-safe | out[0:4096]（设备实测，PASS == expected）[Q96 新增] | `a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba` |
| AB2b-P0-D-safe | row0（设备实测）[Q96 新增] | `c208da86bd1f24e399e744b64d45ee9e59e309026781698c018a1ed598265e0d` |
| AB2b-P0-D-safe | row1（设备实测）[Q96 新增] | `e2e97c9eb316e38bd0cbda423456cfcaaf73274b279a40f04dbcf00c230843be` |
| AB2b-P0-D-safe | rows2..7 全零行（设备实测，未定义/不比较）[Q96 新增] | `e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad` |
| AB2b-P0-D-safe | meta `meta.json` [Q96 新增] | `7899e996d920fd67c2292a5decb32c077db2988deb0c4f993ef6780ccf2b463d` |
| AB2b-P0-A V1 | ELF `probe_ProbeAb2bB8M8K8N512F32_71789d7c80.elf` 3168B（word 49 单字编辑）[Q96 新增] | `71789d7c80abd8c792375f9365d161472fd8b300e9703fd032def86fd7108f4e` |
| AB2b-P0-A V1 | plan `tma_ab2b_p0a_v1_m8k8n512.xkg`（size 未记，产物未入主仓）[Q96 新增] | `20c0c45d74cf8f8f8ffe6fb31579076db6ef3f5f109f5d7e17c5de7ab4024bdd` |
| AB2b-P0-A V1 | input（复用 B8）`tma_ab2b_b8_m8k8n512.input.bin` 32768B [Q96 新增] | `b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0` |
| AB2b-P0-A V1 | expected（复用 B8）`tma_ab2b_b8_m8k8n512.expected.bin` 2048B row0 [Q96 新增] | `0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2` |
| AB2b-P0-A V1 | out full（设备实测，FAIL）16384B [Q96 新增] | `76709ec896da99488aef88e784ecbbc63e2927caa23f5583ad4054a7864a873c` |
| AB2b-P0-A V1 | row0（设备实测，FAIL != expected）[Q96 新增] | `87cf8dd71148169ae3b233e766614b035f6007d8a3ca2cdbe4e6e4bfe1d9391e` |
| AB2b-P0-A V1 | rows1..7 全零行（设备实测）[Q96 新增] | `e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad` |
| AB2b-P0-A V1 | FROZEN.json [Q96 新增] | `c5eb038d4f4c5965438bafe26bbfb9cf0c460bfb33608d26723281572aaa101c` |

- Probe-A 复用 AB2a ELF（同 `7cca64e1…` SHA）[已验证，guard :7798 复用同一 ELF token]。
- AB2a 6 文件与 `evidence_ab2a_*` out.bin/result.json、B8 qa 证据 8 文件：本次只读 sha256 核对一致 [已验证]。
- Probe-A/B8 的产物目录当时记为主仓缺失（gitignored），SHA 仅来自笔记与 qa manifest，未对文件本体复测 [待核对]。**[Q91 校正 2026-12-29]**：两目录现已存在于主仓工作树（gitignored、未提交），文件本体 sha256 复测与上表全部一致 [已验证]（Probe-A `tma_probe_a/` 6 文件：ELF `7cca64e1…` 2672B、plan `7b4dcc32…` 997B、input `f01b6e9e…`、expected `7dcc5f80…`；B8 `ab2b_b8/` 6 文件与 §2 一致）。Probe-A 证据目录实际存在于 `artifacts/xmnpu/qa/tma_probe_a_evidence_20261228_202152/`（8 文件、out_full_sha256 `3a008b10…2400` 与 §1.2 一致）[Q92 校正 2026-12-29]；原笔记记录路径 `p2gemm_static/evidence_tma_probe_a_20261228_202152/` 为路径/命名有误，该路径确实缺失。
- W2/W3 产物与 W3 QA 证据在主仓存在；上表 W2/W3 SHA 由主仓产物文件 sha256sum + result.json 本地复核一致 [已验证]。R120 补：W4a 产物 6 文件与 QA 证据 8 文件在主仓存在，上表 W4a SHA 由主仓产物文件 sha256sum 复核一致 [已验证；result.json 的 out_full_sha256 与 out.bin 一致]。M8N 产物目录当时记为主仓缺失（gitignored），SHA 仅来自 guard 常量/笔记记录 [待核对]。**[Q91 校正 2026-12-29]**：M8N 产物目录 `ab2b_m8n/` 现已存在于主仓工作树（6 文件），expected.bin `6a421aa8…` 与设备 out.bin sha256 一致 [已验证]。

## 3. 已验证事实与禁止外推点

1. C 恒 box1、f10=0x1006（3-desc）[已验证：992 可定位样本，`notes/xmnpu-p2-tma-field-evidence.md`（159 行）]。禁止外推：f10 低字段≠box 行数（gather 反例 f10 固定 0x1a00e 而 P3[1] 1..128）。
2. B box8 仅在 AB2b-B8 dispatch=1 单窗验证 [已验证]。禁止外推：dispatch×B box8 组合（G3）[未验证]；B 行起始语义 d×box_rows 未证实（可能 OOB）[推断]。**[Q96 修订 2026-12-29]**：dispatch=2×B box8×K=2 已由 P0-D-safe 单窗 PASS 验证（§1.9，h1_exact，ts `20261229_120000`，lead 已复核并归档）；dispatch=2×B box8×K=1 行语义由 W3 H1（`both_shift_plus1`，§1.7）解析；K>2/其它 dispatch 组合仍未验证，G3 未完全闭合。
3. f00/f10 bitfield/语义未解码 [已验证=未解码：`tools/xmnpu_isa.py:236-237` 仅 ISA 分类；`tools/xmnpu_asm.py` 无解码器]。禁止把固定值当语义。
4. C box>1 3-desc 无样本（C8 负证据）[已验证=负结果]。禁止假设 C box8 的 f10 取值（不能假设 0x1006 或 0x100c）[未验证]。
5. 8 节点×dispatch1：设计建议（`beam_ab2b_m8k8_design` 笔记 100 行，基线 b107fd2）已实现为 AB2b-M8N 并真机单窗 PASS（§1.5，ts `20261229_004200`，16384B bit-exact）[Q91 校正；已验证=单窗]。但仍为受控单窗探针、非生产/未泛化，禁止写入验收（Gate M2 未达成）。
6. AB2a word8=load-config `0x60209f2000002101` 非字面 d44（d44@12/75，lead 已裁决保留 DemoAdd 前缀）[已验证]。
7. 输入构造：AB2a seed 未记 [待核对]；AB2b-B8 seed 20261230、A[0,k]=2^k、B[k,i]=(k+1)*B0[i]（各行互异，错行可检）[已验证，笔记 §2]。
8. 窗口字结构（Q95 静态逆向，**未入 main**）：窗口字 = [hi32 角色 tag][lo32 基址]（B `0xd2000f01`、C `0xd2001f01`、A `0xd201ef00`）；lo32 数值与窗口基址一致（B 0x2000/0x8000、C 0x4000/0x10000）[推断]；size 不在窗口字内、由 TMA box（width×rows×elem_bytes）推导 [推断]；`updateWindowCfg` 在两库不存在（Q90 前提为假）[直证]；plan xkg/runner 无窗口字段 [直证]。禁止外推：hi32 位级语义、硬件窗口 size 上限、A lo32=0x1b 语义 [未知]；lo32=基址仍为 [推断] 而非 [直证]（Q90 降级状态未完全恢复）。详见 §9.4。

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
- [Q96 追加 2026-12-29] P0-D-safe 单窗 PASS（ts `20261229_120000`，B box8 + dispatch=2 + K=2，h1_exact，lead 已复核并归档）为受控单窗事实；仍非生产/未泛化，禁止写入验收（Gate M2 未达成）。
- [Q96 追加 2026-12-29] P0-A V1 单窗 **FAIL（fail-closed FROZEN）**（ts `20261229_120500`，word 49 单字编辑，classification=garbage_or_nan，row0 nan=20/inf=5）为负语义发现，**不得写成 PASS**；说明改动 B f00 低32（`0x10`→`0x1b010`）破坏了输出，但单窗/单字编辑，不外推为 f00 全语义或通用结论。详见 §1.10。
- [Q96 追加 2026-12-29] Q95 窗口字结构结论（静态逆向，未入 main）：lo32=基址 [推断]、size 由 box 推导 [推断]、硬件窗口 size 上限 [未知] → P0-B（C box2 0x1000）溢出风险仍未知，几何上 [0x4000,0x5000) 安全/在 shared 0x20000 内 [推断]；P0-C 基址假设获支持 [推断+直证混合]。详见 §9.4。
- [Q96 追加 2026-12-29] G5 补充：ab2b_b8 plan 工件有 stale “device NOT RUN”/device_verified=false 字符串 vs 设备证据（B8 PASS ts `20261228_225426`，§1.3）——此为跑前态**元数据过期**，不是新反证；Q95 静态分析无法独立复核设备结果，口径张力如实记录。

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

- **W4b（单节点 dispatch=8+K=8）设计结论（离线，未上机）**：**不建议 W4b-full**。H1 下 block d 消费 B 行 d..d+7，d≥1 即越 8 行 B tensor（d=7 读 14336B 超），当前无安全 oracle；M8N（8 节点×dispatch=1×K=8，16384/16384 bit-exact）为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111；后续可泛化为 K-loop+C box1）；**W4b-lite**（dispatch=2+K=2，B 行 d..d+1，d=1 行 1..2 在界内）仅可选机制探针，需新 K=2 ELF/合同与 lead 单独批准，不阻塞生产。笔记：`notes/xmnpu-p2-ab2b-w4b-design.md`。
- **Q55 字段结论（离线证据整理）**：B box8 f00=0x10 已被设备验证（与 box1 相同：B0=0x00000010，P3[1]=0x00100000）；f00/f10 低字段不是 box 行数编码，行数由 plan P3[1] 承载；f00/f10 语义未解码；C box>1/C_SETUP 零样本（2-desc C_SETUP 不可照搬）；dispatch 行偏移=box 起点行=blockIdx 单位步长（c29 先验+W3+W4a 支持，泛化未证）；H0 已否证，H1（高位编码角色/家族）中低置信、H2 低置信猜测、H3（d200* 窗口字低32位=窗口基址，上16位角色常量）中置信；M8N 为已设备验证的探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）。笔记：`notes/xmnpu-p2-tma-field-hypotheses.md`。
- **W4a Q53-P2 修复**：runner exit 91/92/93 前置失败回显 `RUNNER_RC` 并区分标签（91→`failed_at=lock`、93→`precheck`、无 RUNNER_RC 且无 LOCK_ACQUIRED→lock；94/95 仍 `remote_runner_sha`；124 超时仍 `runner`/`oob_hang`）；删 `VALID_OUTPUT_BYTES` 与 `classify_output(short_ok)` 死参数；W4a 测试 34→46。合同/SHA/waiver 不变。验证：W4a 46/46、W3 30/30、W2 18/18、M8N 16/16、guard 214/214、AB2a 269/269、QA 26/26；生成器 `--check` PASS strict waived=11 且内部 `--no-waiver` FAIL 11；旧合同 waiver 未回归；6 SHA 未变。笔记：`notes/xmnpu-p2-ab2b-w4a-p2fix.md`。
- **边界**：W4b-lite 需新 K=2 ELF/合同与 lead 单独批准；W4b-full 不建议；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W4a 仅单窗受控探针，非生产；不改验收判定；本轮未触设备/未 push。详见 `notes/xmnpu-toolchain-status.md` §175 与 `notes/xmnpu-p3-sdk-sync-20261229-r121.md`。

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
- **Q90 后 beam 重排** `e6723d7`（设计包 +104 行）/ `43c3cb8`（实现级补丁规格 +17 行）：Q90 后安全重排——P0-B 与原 P0-D 有条件批准撤回/改为暂缓（仅离线工件保留、不得 --run）；修订顺序 P0-A V1→V3→V2 → P0-D-safe（B box8 窗 [0x8000,0xC000)、plan SHA 必新）→ 窗语义确定后再评 P0-B/P0-C；**未入 main、Q90 后 P0-B/原 P0-D 设备窗暂缓**。**[Q96 注 2026-12-29]**：Q93 设计复核（`3ade897`）发现 P0-A plan 复用错误（P0 关键：plan SHA 必新，不能复用 `97540bcb…`）；ds `891500d` 已修复（per-variant 新 plan/新 ELF 文件名/新 marker/新合同，V2 DEFERRED/`--run` hard-refuse）；beam 复审 `670ff62` 确认代码一致（P0A 33/33、P0D 31/31、guard 214/214）。P0-D-safe 已按此顺序执行并 PASS（§1.9）；P0-A V1 已执行并 FAIL（§1.10）。详见 §9.2。

### 8.3 设备状态与未解项（现行）

- **C8/C box>1 仍 blocked**（§1.4：3-desc C_SETUP 恒 23 词、f10=0x1006、C 恒 box1；无样本）。
- **W4b-full 不建议**（§7：H1 下 block d 消费 B 行 d..d+7，d≥1 越 8 行 B tensor，无安全 oracle）。
- **P0-B/W4b-lite 设备窗未批准**（Q90 后 beam 重排已存在 `e6723d7`/`43c3cb8`，等待 lead 批准）；历史上 W3/W4a 已按单窗纪律完成并清理。**[Q96 注 2026-12-29]**：现行窗口状态更新至 §9.3——P0-D-safe PASS 完成（ts `20261229_120000`，无需再窗）；P0-A V1 已执行并 **FAIL**（fail-closed FROZEN，ts `20261229_120500`，§1.10）；V3 未执行（暂不批准；beam 2fad531/bc9ab5e 复审建议；lead 批准仍需）；V2 deferred（禁排窗）；P0-B/原 W4b-lite 继续暂缓。**[P0-B2' 2026-12-29]**：P0-B2'（C box2, W4b-lite ELF）单窗已执行/FROZEN box2_spill（ts `20261229_163747`，attempts=1，no retry）——rows0..1 H1 exact 但 row2 spill，`cbox2_proven=false`/`production_ready=false`；见 §1.11。P0-B 类仍暂缓（不重试同窗）。
- **f00/f10 精确语义未解**；**B 窗低32=基址 [待证/推断]**（Q90 降级）；dispatch 泛化、K>8、FMA、模板 blob 位置、规划器代码定位、C box>1 patch（内核模板层）均未解（Q90 残余不确定性＋§3/§5）。

### 8.4 Route A 参考（GEMM 路线，非 AB2b 探针，本台账仅引用不入验收）

- `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/`（22 文件）单窗 PASS：M=4/K=256/N=128 f16，result.json ok=True，vs_f32_reference max_abs=0.0013637542724609375≈1.363754e-3（atol/rtol=0.02），runner sha verified `6cccfb7a…`（179896B，同 §5.1），finished_at 2026-12-29T05:20:24+0800。OC>64 场景（N=128）。

### 8.5 建议的下一证据缺口（供 beam/lead 重排参考）

1. **窗口字低32=基址 vs 大小语义**（Q90 降级 [待证/推断]）——建议先 P0-A/P0-D 设备探针确认窗口语义与 size，再定 P0-B/P0-C（Q90 总评）；此为 P0-B/W4b-lite 单窗的前提。**[Q96 注 2026-12-29]**：Q95 静态逆向（`54bfb28`，未入 main）已部分回答——窗口字 = [hi32 角色 tag][lo32 基址]，lo32 与基址一致 [推断]、size 不在窗口字内由 TMA box 推导 [推断]；**硬件窗口 size 上限仍 [未知]**（P0-B 溢出关键），hi32 位级语义/A lo32=0x1b 语义 [未知]。P0-D-safe PASS 与窗口推导一致（B box8 [0x8000,0xC000) 工作）；P0-A V1 FAIL（§1.10）为 B f00 单字编辑负证据，不直接解窗口 size。详见 §9.4。
2. **P0-B 单窗暂缓**（基址口径下 C box2 0x1000＞窗 0x800 溢出风险），需窗语义确认后重排；plan-only 不宜作安全默认。
3. **W4b-lite 需复核窗大小语义**（B 窗 [0x8000,0x9000)、H1 d=1 行2 起点 0x9000）与 Q90 软门。~~建议顺序 P0-B→P0-D~~ **[Q92 校正 2026-12-29]**：原建议出自 Q90 前 W4b-lite 评审 `0566b9d`，已被 Q90 后 beam 重排 `e6723d7`/`43c3cb8` 取代（P0-B 与原 P0-D 有条件批准撤回/改为暂缓，仅离线工件保留、不得 --run）；修订顺序：先 P0-A V1→V3→V2（几何/窗不变）→ P0-D-safe（B box8 窗 [0x8000,0xC000)、plan SHA 必新）→ 若窗语义仍不定则运行时只读 dump/厂商文档（需授权）→ 窗语义确定后再评 P0-B/P0-C；P0-B 需重新评审后方可 device-run。
4. **C8/C box>1 仍 blocked**（无样本、C_SETUP 恒 23 词/f10=0x1006）；模板 blob 位置/C box>1 patch 属内核模板层，两库静态不可证。
5. **f00/f10 精确语义、dispatch 泛化、K>8、FMA**（Q90 残余不确定性＋§3 禁止外推点）。
6. **G1 runner 代码级缺口**（runner 脚本不在执行前校验远端二进制 SHA/存在性）——W4a 已加锁内 SHA 门（fail-closed 94/95），但 runner 脚本本身未修；Route A 已用锁内 sha_verified=true。
7. **G7 AINR/独立复现**仍无 plan/几何配对真值，不构成 B box8 证据（§5）。

## 9. Q96 核对补记（2026-12-29 12:06 基线 `82d8120`/R133，只读离线）

> 本节为 Q96 任务（分支 `qwen/p2-ab2b-ledger-refresh-v2`，基线 `82d8120`/R133，含 Q90/Q91/Q92 台账修正）核对补记：仅保守校正/追加，不触设备、不改代码/工具/其它笔记、不 push。区分四态：**已真机**（有落盘证据、lead 已复核归档）/ **离线待集成**（分支提交未入 main；lead 复核状态逐条注明）/ **建议**（设计结论）/ **未解**（语义/几何未解码）。本轮新增证据源均在功能分支、未入 main（逐一 `git merge-base --is-ancestor <c> 82d8120` 核验为假）；唯 P0-D-safe 与 P0-A V1 证据归档在主仓 `artifacts/xmnpu/qa/`（lead 归档）。

### 9.1 已真机事实（新增，lead 已复核归档）

- **P0-D-safe（B box8 + dispatch=2，K=2）单窗 PASS**：ts `20261229_120000`（本地执行 2026-12-29 11:59:33–11:59:35）；exit=0、attempts=1、retry=false、variant_switch=false、无 FROZEN；out 16384B full sha `99208cc8f0248687b2f84fa9c3daeb5aa933aa90b3e3a99e737ee0def7f9e436`；out[0:4096] sha `a3521e7e…5eba` 与 expected 逐字节一致（h1_exact）；row0 sha `c208da86…`；rows2..7 全零（未定义/不比较）；Path C max_abs=0.0、严格 ULP max=0（仅诊断）；boot_id `26dedf3e…` 不变、cleanup ok；runner 锁内 SHA verified `6cccfb7a…`（179896B）。详见 §1.9。**单窗 PASS，仅此一次**。
- **P0-A V1（word 49 单字编辑，B f00 低32 `0x10`→`0x1b010`）单窗 FAIL（fail-closed FROZEN）**：ts `20261229_120500`；exit1、failed_at=compare、classification=garbage_or_nan；out 16384B full sha `76709ec896da99488aef88e784ecbbc63e2927caa23f5583ad4054a7864a873c`；row0 sha `87cf8dd71148169ae3b233e766614b035f6007d8a3ca2cdbe4e6e4bfe1d9391e` != expected `0f858de6…`（B8 row0）；row0 nan=20/inf=5/nonzero=512；rows1..7 全零；runner lock/sha verified/rc=0；boot_id 未变；cleanup REMOTE_GONE；FROZEN.json sha `c5eb038d4f4c5965438bafe26bbfb9cf0c460bfb33608d26723281572aaa101c`。详见 §1.10。**这是 fail-closed 负结果，不得写成 PASS**；单字单点编辑，不外推为 f00 全语义。
- 证据归档（均主仓 `artifacts/xmnpu/qa/`，存在已核验）：`ab2b_p0d_evidence_20261229_120000/`（8 文件 + manifest 13 项含 6 产物）；`ab2b_p0a_v1_evidence_20261229_120500/`（9 文件含 FROZEN.json）。结果笔记 `notes/xmnpu-p2-ab2b-p0d-b8-device-result.md`（34 行，`2e83137`）**未入 main、待集成**。

### 9.2 离线实现/评审（分支提交未入 main；未设备批准；lead 复核状态逐条注明；Q93/Q94/beam/Q95 已 lead 复核）

- **Q93 设计复核** `3ade897`（分支 `qwen/p2-ab2b-p0a-p0d-design-review`，基线 `43c3cb8`）：`notes/xmnpu-p2-ab2b-p0a-p0d-design-review.md`（40 行）。发现 **P0 关键设计错误**：设计包称“B8 plan SHA 直接复用”（`97540bcb…`）错误——plan 绑定 ELF 文件名（嵌 SHA 前缀）/kernel 名/marker，新 ELF→新 SHA→新文件名→plan SHA 必新；另设计包 line85“需新 ELF（窗立即数 0x9000→0xC000）”与补丁“ELF 可复用”矛盾（补丁正确，窗尾非 ELF 立即数）。V2 风险（C f10 bits3:1 3→6 或切换 C_SETUP 23→24 词，中-高风险且后果严重）建议延后。
- **ds 修复** `891500d`（分支 `ds/p2-ab2b-p0a-p0d`）：P0-A plan 绑定修正——per-variant 新 plan（`p0a_plan(variant)`，新 ELF 文件名/新 marker/新 plan SHA），guard 不再用 B8 plan SHA 作 P0-A pinned；V2 DEFERRED/NOT SCHEDULABLE（`--run`/`--dry-run`/`run_once` 全 hard-refuse rc=4）。**未入 main**。
- **Q94 窗口审计** `a883185`（分支 `qwen/p2-ab2b-p0d-window-audit`，基线 `cdb404b`）：`notes/xmnpu-p2-ab2b-p0d-window-audit.md`（40 行）。P0-D-safe 独立复核全部通过（ELF `9bda4e7d…` 2696B 与 W4b-lite 逐字节同、plan `b1ac99de…` 1117B 仅 B TMA box `512,2,1`→`512,8,1`、H1 独立重算两行逐字节一致、exact-Fraction 交叉 0/1024 差异、测试 31/31、guard strict PASS waived=12/no-waiver FAIL errors=12）；结论：可有条件批准进入单窗候选（与 beam `5c5d4cc` 一致），本审计无阻断；最终批准以 ds 修复落地后复审为准。**已 lead 复核、未入 main**。
- **beam 安全评审 + 复审** `5c5d4cc`（11:42）/ `670ff62`（12:04，分支 `beam/p2-ab2b-p0a-p0d-review`）：`notes/xmnpu-p2-ab2b-p0a-p0d-safety-review.md`（26 行）。结论：P0-A 计划绑定阻断已消除（`891500d`）；**P0-A V1/V3 可进入单窗候选（非设备批准）**，仍需 lead 逐窗批准；**P0-A V2 保持禁止排窗**（DEFERRED）；**P0-D-safe PASS 合预期**；P0-B/原 W4b-lite 继续暂缓。复审确认代码一致（lead 复核 P0A 33/33、P0D 31/31、guard 214/214 PASS）。**未入 main**。
- **Q95 窗口表解析静态逆向** `54bfb28`（分支 `qwen/p2-window-parser-decode`，基线 `480846c`/R132）：`notes/xmnpu-p2-window-parser-decode.md`（53 行）。结论见 §9.4。**已 lead 复核、未入 main**。

### 9.3 现行窗口状态（截至 2026-12-29 12:10，lead 更新后）

| 窗口 | 状态 | 备注 |
|---|---|---|
| P0-A V1 | **FAIL（fail-closed FROZEN）** | ts `20261229_120500`，garbage_or_nan，§1.10；负证据，不得写成 PASS |
| P0-A V3 | **暂不批准（未执行）** | beam 2fad531/bc9ab5e 复审建议；lead 批准仍需 |
| P0-A V2 | **deferred（禁排窗）** | C_SETUP 模式切换风险中-高；`--run` hard-refuse（rc=4） |
| P0-D-safe | **PASS 完成** | ts `20261229_120000`，无需再窗 |
| P0-B（C box2） | 暂缓（P0-B2' 已执行单窗/FROZEN box2_spill） | 硬件窗口 size 上限未知；P0-B2' ts 20261229_163747 单窗 fail-closed（box2_spill，rows0..1 H1 exact 但 row2 spill，cbox2_proven=false）见 §1.11；不重试同窗 |
| 原 W4b-lite（B box2） | 暂缓 | 同上；beam 复审继续暂缓 |

### 9.4 Q95 窗口语义结论（证据分级；静态逆向，已 lead 复核、未入 main）

- **[直证]** `updateWindowCfg` 在 libxnnl/libxnumd 两库不存在（无符号、无字符串）；`0x640d7c` 非函数入口，是 `std::__variant_detail::__dtor<midaRWL2BNodeParams>`（0x640d14 起 116B）内的 `ret`——**Q90 前提为假**。
- **[直证]** 窗口字是内核模板静态数据、非 XNNL 代码解析（.text 对 0xd200/0xd201/0x8000 立即数零命中）；plan xkg 只有 TMA box 维、无窗口基址/大小字段；runner `build_tma_desc`（`tools/npu/src/xmnpu_kgraph_run.cpp:851-879`）生成 64B MIBoxTmaLsArgs 仅 fmt/gid/P1/P2/P3/VA、不含窗口字段。
- **[推断]** 窗口字 = [hi32 角色 tag][lo32 基址]：B `0xd2000f01`（lo32 0x2000 box1 / 0x8000 box8）、C `0xd2001f01`（lo32 0x4000 3-desc / 0x10000 stock）、A `0xd201ef00`（lo32 0x1b，语义待定）；lo32 数值与窗口基址一致；B box1→box8 lo32 变 4×（0x2000→0x8000）而 box bytes 变 8×（0x800→0x4000）→ lo32 非 box bytes。
- **[推断]** size 不在窗口字内、由 TMA box 推导：box bytes = width×rows×elem_bytes；窗口范围 = base + box bytes（逻辑构造）：B box8 [0x8000,0xC000)、C box2 [0x4000,0x5000)。
- **[未知]** hi32 位级语义；硬件窗口 size 上限（P0-B 溢出关键；Q90“C 窗 size 固定 0x800”假设未证，B box8 0x4000 box 成功加载弱化但未确证否）；A 窗口字 lo32=0x1b 语义；MIBoxTmaLsArgs E/F/I/J/K/L 映射与 f00/f10 低字段语义。
- **对 P0 影响**：P0-D-safe PASS 与窗口推导一致（B box8 [0x8000,0xC000) 工作）[直证+推断]；P0-C 基址假设获支持（base=0x8000 已由 B box8 PASS 证安全）[推断+直证混合]；P0-B（C box2）几何上 [0x4000,0x5000) 安全/在 shared 0x20000 内 [推断]、溢出风险 [未知] → 仍属探索性，需设备验证。
- **元数据过期标注**：ab2b_b8 plan 工件有 stale “device NOT RUN”/device_verified=false 字符串 vs 设备证据（B8 PASS ts `20261228_225426`）——**元数据过期，不是新反证**；Q95 静态分析无法独立复核设备结果，口径张力如实记录。
- **最优先下一步（Q95 建议）**：设备探针 P0-A dump 运行时 MIBoxTmaLsArgs(0x40B) 与内核模板字做相关（只读、持锁）；或获取 vendor 3-desc B box>1 参考样本观察窗口字随 box 变化规律。**[Q97 注 2026-12-29]** `bc9ab5e` 指出当前 runner/证据链无可审计 TMA/MIBoxTmaLsArgs dump 接口，未发现 sys/debugfs/厂商日志证据；设备 dump 暂不作默认下一步（仅备选，需 lead 批准与安全评审）。

### 9.5 未决问题（现行，更新）

- **硬件窗口 size 上限未知**（P0-B/P0-C 溢出风险关键；Q95 未解②）。
- **hi32 角色 tag 位级语义**；**A 窗口字 lo32=0x1b 语义**；**MIBoxTmaLsArgs E/F/I/J/K/L 映射**；**f00/f10 低字段语义**（Q95 未解①③④）。P0-A V1 FAIL（§1.10）为 B f00 单字编辑负证据，提示 f00 低32 改动可破坏输出，但单点不足以解 f00 全语义。
- **P0-A V1 FAIL（已执行）**；**V3 暂不批准（beam 2fad531/bc9ab5e 复审建议；lead 批准仍需）**；**V2 deferred（禁排窗）**。
- C8/C box>1 仍 blocked（§1.4）；W4b-full 不建议（§7）；G1 runner 代码级缺口（§8.5 第 6 条）；G7 AINR/独立复现仍无 plan/几何配对真值（§5）。
- lo32=基址仍为 [推断] 而非 [直证]（Q90 降级状态未完全恢复；Q95 提供静态支持但硬件确认仍需）。

_最后更新：2026-12-29（Q96 核对补记 §9：P0-D-safe 单窗 PASS（§1.9/§9.1，lead 已复核归档）、P0-A V1 单窗 FAIL（§1.10/§9.1，fail-closed FROZEN 负证据）、Q93/Q94/beam 安全复审与 ds `891500d` 修复（§9.2）、现行窗口状态 P0-A V1 FAIL/V3 暂不批准/V2 deferred（§9.3）、Q95 窗口语义结论（§9.4）、未决问题更新（§9.5）；§2 新增 P0-D-safe/P0-A V1 SHA 行；§3 第 2 条修订与第 8 条窗口字结构新增；§5 Q96 追加；§8.2/§8.3/§8.5 Q96 注记；基线 main `82d8120`/R133）。历史：Q91 核对补记 §8（基线 main b79b873/R131）；R121 补记 W4a Q53-P2 修复、W4b 决策与 Q55 字段结论（基线 main c45838b）。_

## 10. Q98/Q99 核对补记（R136 集成，2026-12-29）

> 本节为 R136 集成任务（beam，分支 `beam/batch-r136`，基线 main `d939d0d`/R135）新增，仅追加核对补记；不重写 §1–§9 历史。cherry-pick 映射：Q98 `fda382c`（分支 `qwen/p2-tma-cbox-gt1-repo-scan`），Q99 `ab1f6e6`（分支 `qwen/p2-ab2b-bell-apk-scan`）；集成后映射为 Q98/Q99，主仓入 R136。本批仅新增笔记/台账/文档/SDK，不触设备、不改代码/工具、不 push。

### 10.1 零命中结论与证据数字（仅主机静态，非设备）

- **Q98（全仓/可读工作区盲区扫描）**：扫描 262,477 个文本文件（22,919 含 TMA 标记、5,549,696 条 node 行）+ 厂商库/ELF；3-desc（a/b/c DemoAdd）C box>1：**仅 2 例，均为 P0-B 探针**（`notes/xmnpu-p2-ab2b-p0b-cbox2.md` 及 sdk 镜像，kernel `ProbeAb2bB8M8K8N512F32`，c_p1=2）；**非探针 0 例**。3-desc C_SETUP f10 bits3:1≠3 变体：0 例（厂商库 libxnnl sha `c3f96635` 8.7MB f10 C_SETUP 仅 `0x1006`×3（3-desc，bits3:1=3）、`0x100c`×67（2-desc，bits3:1=6）、`0x1a00e`×12（gather，bits3:1=7）；所有 3-desc DemoAdd ELF C f10 恒 `0x1006`）。其余 4,909 个 C box>1 命中均为 1-desc 或 2-desc，非 3-desc DemoAdd 模板，不可迁移为 P0-B 依据。松散 blob 检测在 GroupNorm/Softmax 内核报出 20 个 "flag"（c_f10=0x1d00e/0x2500e 等），但 C 窗均无效，判为假阳性，不构成权威样例。
- **Q99（.bell/APK/截断 mida 补扫）**：18 个 .bell OMDL（6 主含 3 ELF + 12 stripe）、o3root1.apk=KernelSU manager 无 NPU、shizuku-base.apk=Shizuku 无 NPU、8 截断 mida=完整 bell ELF 前缀、3 完整 mida、>20MB 代表样本有界扫描；精确描述符计数（A_f00/B_window/C_window_3d/C_f10_3d/C_f10_2d/C_f10_gather/Csetup_start_3d/d44_12）全 0，零命中；f10 命中为 ARM64/AINR/假阳性。stripe bell/AINR 内核 ELF 的 f10 字（43–48 个/文件）bits3:1∈{1,2,6}，无 C_window 前导，非 DemoAdd C_SETUP；宿主 dispatcher ELF f10 字（267 个）为 ARM64 指令假阳性。

### 10.2 对 P0-B/P0-C 的影响（维持暂缓）

- **P0-B（C box2）维持暂缓**：全仓 + 可读工作区 + 厂商库 + 设备 AINR 样本均无 3-desc C box>1 的非探针权威样例；C box>1 仅在探针契约（P0-B 笔记）与 1/2-desc 实验中出现。f10 bits3:1≠3 的 C_SETUP（0x100c/6=2-desc、0x1a00e/7=gather）属其它模板族，与 3-desc DemoAdd（0x1006/3）不同；Q89/Q90 已述 C box 静态不可见、运行时经 populateTmaDescription/tmaConfig 补丁。与既有结论一致：Q88/Q89/Q90、C8 evidence（992 个 3-desc ELF 全 P3[1]=1）、field-evidence §10（AINR 不可审计）。
- **P0-C 维持原状态**：无新证据。
- **不能据此称"不存在"**：设备端样本、部分大文件、缺失 `.tmp_device_queue/run/work/efficientnet_lite4/plan.xkg` 仍为盲区；主机静态侧已穷尽，但不作绝对性结论。

### 10.3 盲区（未覆盖）

1. 大文件跳过（>20MB）：fsr402_full/int8_full 的 plan.xkg（22–118MB）、device.log（71MB）——多为 conv/FSR4 生产计划（mode 2），非 DemoAdd 3-desc，但未逐行审计；部分大文件（int8_full nomemplan 102MB、其余 evidence plan.xkg、p3_fsr4 device.log）仅扫代表样本（同编译器格式），有界检查，非穷尽。
2. `.bell`（OMDL 容器）已深提取（Q99），但设备端样本未扫（任务禁触设备）。
3. 截断的 `extracted_npu_elfs/*.mida` 已比对为 bell ELF 前缀（Q99），无新证据。
4. 代码生成的计划（探针 .py 经 build_tma_desc 构造，非字面 node 行）未作文本扫描，改由 ELF 扫描覆盖。
5. `.tmp_device_queue/run/work/efficientnet_lite4/plan.xkg`：路径不存在（stat 失败），未覆盖。
6. o3root1.apk/shizuku-base.apk 已扫（无 NPU）；其余 APK/设备端样本未扫。

### 10.4 状态维持（本批不宣称任何变化）

- **V3 暂不批准**（beam 2fad531/bc9ab5e 复审建议；lead 批准仍需）；**V2 deferred/禁排窗**；**P0-B C box2 暂缓**；**P0-C 暂缓**；**W4b-lite 不运行**；P0-D-safe PASS 完成（ts `20261229_120000`，无需再窗）；P0-A V1 FAIL（fail-closed FROZEN，ts `20261229_120500`）。
- 若需解阻 P0-B：需设备端探针或含 3-desc C box>1 的厂商 AINR 样本；**须按 AGENTS §5 交 ds 子代理并经 lead/用户批准**（设备探针类任务一律优先交 ds；iceman 可派其他纯离线任务，beam 仍可用于只读调研/评审）。
- 本批不宣称 M2/验收变化/发布就绪；Gate M2 未达成；v1.0 验收 3 PARTIAL 维持；不改 PASS/PARTIAL/阈值/口径。
- 建议：主机静态侧已无更多可挖（Q98/Q99 零命中）；进一步收窄需设备端/厂商 AINR 样本（交 ds 子代理）或提取 APK 内 NPU blob；现有静态证据已足够支持 P0-B 暂缓，无需为 C box2 强行找依据。


### 10.5 Q100 有界独立复核补记（引脚 `67f1a61`）

- **Q100**（分支 `qwen/p2-ab2b-bell-apk-review`，commit `67f1a61`）：抽样复核 2 主 .bell + 2 APK + 8 截断 mida，8B LE 精确计数全 0，支持 Q99 零命中；offset 仅近似值差异（实测 0x5c18/0x5da8 vs "~0x5c14"；0xb0700 vs "0xb0800"），不影响结论；P0-B/P0-C 维持暂缓无反证。不夸大"绝对不存在"；设备端探针仍为唯一解阻路径。

_最后更新：2026-12-29（R136 集成：Q98/Q99 cherry-pick 入主仓，§10 核对补记；基线 main `d939d0d`→本批提交）。_

### 10.6 R145 M8N 生产化集成补记（host-only；2026-12-29）

- 集成（worktree `ice/batch-r145`）：Q123-Q127 笔记 + beam `gemm_f32_m8k8_ab2b` opt-in 实现（默认 conv/Route A 不变；仅 `--gemm-backend ab2b-m8n` 精确几何 MatMul/Gemm 走冻结 plan/ELF）；Q127 仅修 guard 注释/status 文案（逻辑/waiver/阈值不变）。
- Q128 复核后小修：compile_model 物化冻结 probe ELF token（Q124）；`gemm_f32_m8k8_ab2b` 注册为内部 IR op（Q125，避免 emit_ir/verify 未注册）；impl 笔记/guard 文案校正。
- **未闭环/限制（阻塞生产运行宣称）**：compile_model M8N 分支用合成 IR（ab 零初始化占位）产冻结 plan/ELF，不打包真实 A/B 输入；运行时需按冻结契约自行提供 32768B `ab`（A[8,8]+pad+B[8,512]）；`run_reference=True` 仅对合成 IR 计算。未触设备/未 push；不宣称 M8N 生产运行闭环/M2/通用 AB2b 完成。
- 证据（冻结迁移）：`artifacts/xmnpu/qa/ab2b_m8n_evidence_20261229_004200/`（result.json 为准；guard_summary dc49b303… 旧文案留存）+ `artifacts/xmnpu/p2gemm_static/ab2b_m8n/`；guard strict waived=18 / `--no-waiver` FAIL 18。

### 10.7 AB2b 探针1（C box1+dispatch4）主机实现与复核（R146，host-only）

- 集成（`ice/batch-r146`，基线 main `522ee67`）：`0ff79cf` 剩余探针方案 v2、`62243c9` + `42b641f` 探针1 实现/分类/guard、`c6cbbdd` Q129、`159420e` Q130、`2664e53` Q131 runbook；SDK notes/tools 镜像。
- 参数：dispatch=4、A/B/C box=[1,8,1]、复用 ELF `9bda4e7d…`/input `ed132985…`；plan `937eaa3b…`、expected rows0..3 `7dc64e4a…`（rows0..1 `a3521e7e…`）；guard strict waived=12 / `--no-waiver` FAIL 12。B 读末 0xA800<0xC000；C 写末 0x6000<0x8000；C 声明窗 [0x4000,0x4800) 超 0x1800=KNOWN RISK。
- 解释：rows2..3 为 G3/H1 外推假设检验；`rows23_mismatch` 显式 FROZEN（G3 否证）；`dispatch_rows_ok` 仅 rows0..3 H1；不证 C box2/f10/窗口 size/M8N 8 行或生产就绪；探针1 plan-only（工具无 `--run`），设备单窗 **未执行/pending**（按 AGENTS 交 ds、lead 明确安全门；Q131 仅 runbook）。
- 不触设备/不 push；不宣称 M2/验收变化/发布就绪；D1–D9 待用户。

### 10.8 R147 探针1 设备单窗 PASS + M8N 输入闭合（host + 1 device window；2026-12-29）

- **探针1 单窗（ds；`.worktrees/ds_dispatch4_window` @ca87331；`5556838`）**：**PASS**，唯一分类 `dispatch_rows_ok`；rows0..3 = H1 外推逐字节（rows0..1 `a3521e7e…`，rows2..3 `4470f7ce…`），rows4..7 全 0x55 sentinel，全缓冲 NaN/Inf=0；out 16384B sha `2dff356e…`，expected 8192B `7dc64e4a…`；RUNNER_RC=0、attempts=1、FROZEN=false、boot_id/root/runner SHA 正常、远端目录已清理。证据 `artifacts/xmnpu/qa/ab2b_dispatch4_evidence_20261229_191956/`。限制：单窗/单形状/单 ELF n=1；C 声明窗 [0x4000,0x4800) 超 0x1800 本窗未 fault，但不证 G2/窗口上限；不证 C box2/f10/M8N 8 行/生产就绪；dispatch=8/多轮未做且禁止。
- **M8N 输入闭合（`a96daae`；Q132 `b4484c4`）**：`pack_m8n_ab`/`unpack`/`validate` 真实 A[8,8]+B[8,512]→32768B `ab`；`compile_model` 支持 `m8n_input`/`m8n_inputs`/`m8n_a`/`m8n_b`/`sample_inputs`/`m8n_allow_synthetic`，返回 `CompileResult.m8n_ab`/`m8n_input`；真实 `run_reference` 用 `hex:` init 且与 probe simulate 一致，冻结 plan `4293a675…`/ELF `fa430f55…`/expected `6a421aa8…`/input `b762a11c…` 不变；无真实输入且 `run_reference` fail-closed `E_M8N_INPUT_REQUIRED`。`test_xmnpu_m8n_production.py` 49/49、probe 16/16（Q132 主机只读复核）。缺口：CLI 无真实 A/B 参数（API-only）、`compile_model` 不写 `input.bin`、`m8n_inputs`/`m8n_allow_synthetic` 测试覆盖不足、非有限值未检查、Q132 建议（`notes/xmnpu-p2-ab2b-m8n-input-review.md`）；不宣称设备生产闭环。
- **Q133（`cd96551`，30 行）复核**：固定 M8N 路线已证 8 行 bit-exact（8 节点×dispatch=1×K=8、共享 B box8；设备证据 `20261229_004200`）；探针1（C box1+dispatch=4）仅证 dispatch=4/K=2 的 4 行/G3，不证 8 行、不证 C box2，非 8 行目标所需；C box2/两次 dispatch/新 ELF 路线无权威模板、f10 未解、窗口 size 未知，探针2 前置不具备且不重试；探针3（row2 确定性）价值低；下一步为 M8N CLI 真实 A/B、`input.bin`、非有限值、测试闭合。核心计算语义+固定 M8N 生产达成，通用部署路径/异常诊断仍未闭环。
- **M8N 主机生产闭环（`375edfb`/等效 `9ef208a`；Q134 `fa5f081`、Q135 `c783456`）**：CLI 增加 `--m8n-ab/--m8n-a/--m8n-b/--m8n-allow-synthetic` 与 `--out`（raw LE f32 尺寸/互斥/conv 守卫 fail-closed）；真实非合成输入原子写 `out_dir/input.bin`（32768B，合成不写，允许覆盖，report `artifacts.m8n_input` path/source/b_source）并使 `--reference` 真算；probe/compile 双层拒绝 NaN/Inf（`E_M8N_INPUT_NONFINITE`，allow_synthetic 仍拒）；`--m8n-b` 与 initializer B 不一致 `E_M8N_B_MISMATCH`；API `m8n_inputs` mapping B 同查；CLI 错误统一退 2（Q135 裁决；Q134 稿“退1”以本实现为准）；`test_xmnpu_m8n_production.py` 57/57、probe 16/16、QA 30/30；冻结 plan `4293a675…`/ELF `fa430f55…`/expected `6a421aa8…` 不变。**限制**：设备侧 production runner 实跑未做（本批 host-only、不触设备）；不宣称 C box2/f10/窗口上限/通用 GEMM；v1.0 暂停。
- **R147 集成（`ice/batch-r147` @ca87331）**：cherry-pick `5556838`、`a96daae`、`b4484c4`；同步 SDK notes/tools/README/CHANGELOG 与 toolchain-status。不改 guard/阈值/合同/验收判定；不触设备（除 ds 既有单窗）/不 push；v1.0 按 m04387 暂停。
- **Q136 完成度审计（`0a902b2`，20 行）**：按 Q133 四维+固定 M8N 口径四维全闭合（①核心语义 ②固定 M8N 生产 ③通用部署限 M8N ④异常诊断），AB2b 可宣称“完成”；限制=固定几何 M=8/K=8/N=512 f32、非任意 GEMM；C box2/f10/窗口上限/通用 GEMM 未证且非固定 M8N 所需（保留未证非阻断）；设备证据经 SHA 匹配迁移（CLI 产物与设备已验产物 SHA 全同，免新窗；生产 runner 文件名适配未实跑）；API 层互斥未拒低风险非阻断（CLI 严拒；toolchain-status 原“互斥/API 同拒”已按本审计修正）。v1.0 按 m04387 条件性恢复（待用户接受固定 M8N 口径/C box2 延后非阻断）。
- **Q137 就绪审计（`aeee739`，18 行）**：v1.0 恢复条件已由用户 m06037 满足（接受固定 M8N、C box2/通用 GEMM 延后非阻断）；D1–D9 待用户、v1-perf 设备窗待 D3、push 需新授权；可立即文档项=release-notes QA26→30、acceptance/README 头、final-report 历史标注、README 计数、ledger 尾、R137–R151 记录、SDK 同步；本轮 R152 已处理文档/SDK；验收判定不变。AB2b 未证项（C box2/f10/窗口上限/通用 GEMM）已纳入 v1.x 计划（R151，用户 m06044），非 v1.0 阻断；探针1 只证 4 行/G3，探针2 前置不具备暂缓不重试，探针3 关闭。

_最后更新：2026-12-29（R152/Q137 文档批；当前 main `e154164`/R151 + R152；AB2b 固定 M8N 完成、广义 AB2 入 v1.x，v1.0 收尾恢复；未触设备/不 push）_
