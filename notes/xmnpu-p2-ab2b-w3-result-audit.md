# P2-AB2b-W3 唯一单窗 PASS 结果独立主机侧复核（Q49）

> **2026-12-29 更正注（Q105/Q110/Q111，R139 集成）**：本笔记含历史阶段判断；其中“M8N 生产默认/安全默认/推荐 M8N 生产化”等表述以 Q105/Q110 为准更正为：M8N 为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI，非当前生产默认）；通用 GEMM 默认仍 **Route A**。AB2b 全解/P0-B2' 未验证；Gate M2 未达成不变。

> 复核日期 2026-12-29；复核者：本地 Qwen 子代理（只读离线；不改代码、不触设备、不 push）。
> 工作树 `.worktrees/qwen_ab2b_w3_result_audit`，分支 `qwen/p2-ab2b-w3-result-audit`，基线 `fd9a73b`。
> 证据：主仓副本 `artifacts/xmnpu/qa/ab2b_w3_evidence_20261229_020500/`；ds worktree 原件
> `.worktrees/ds_ab2b_w3/artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w3_20261229_020500/`。

## 1. 提交与证据完整性 — PASS

- `git show --stat fd9a73b`：仅 `notes/xmnpu-p2-ab2b-w3.md` 修改，+47/-10，与 lead 记录一致。
- `git status` 干净（复核前后均干净；临时 symlink/tmp 用后已删）。
- 证据 8 文件齐全（result.json、out.bin、runner.txt、run_tma_probe_ab2b_w3.sh、
  health_before/after.json、guard_summary.txt、sha256sums.txt）；主仓副本与 ds worktree
  原件 `cmp` 逐字节一致（8/8 IDENTICAL）。
- `sha256sum -c`：证据目录 7 个证据文件全部 OK（sha256sums.txt 为合并清单，其中 6 个
  产物条目在产物目录验证）；产物目录 5 文件全部 OK；SHA256SUMS 自身 sha `0dc3dfc7…` 一致。
- 6 个产物 SHA/大小与 lead 记录一致：ELF `1b34824c…`/2656、plan `c0cedf23…`/943、
  input `379fd698…`/32768、expected `8d77a91b…`/4096、meta `17211d0a…`/17579、
  SHA256SUMS `0dc3dfc7…`/474。

## 2. 数据逐字节复核 — PASS

- out.bin 16384B，full sha256 `a4d6b2c1e237e7554a511c99818bb8f3efc8834557f769f345efd4b41f696d56` ✓。
- `out[0:4096]` 与 expected.bin（4096B，sha `8d77a91b…`）逐字节一致 ✓。
- 行布局：512 float/行 = 2048B；row0 偏移 0、row1 偏移 2048（非 4096）。
- row0 lane0/lane1 = 2.0/4.0；row1 lane0/lane1 = 4.0/12.0；R = 12.0/4.0 = 3.0。
- (L,R) = (4,3) → `both_shift_plus1`（H1：A/B/C 均 +1 行偏移）✓，与 result.json 一致。
- rows2..7 全零（仅记录不判定）✓；全 16384B 无 NaN/Inf ✓。

## 3. result.json / runner 一致性 — PASS

- result.json：ok=true、match=true、failed_at=null、attempts=1、retry=false、
  variant_switch=false、timestamp=20261229_020500、output_size_ok=true、out_bytes=16384、
  compare_range=out[0:4096]、undefined_rows=2..7、error=null ✓。
- health_before/after：均 ok=true、uid=0(root)、boot_id before=after=
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、problems=[]、transition_problems=[] ✓。
- cleanup：ok=true、rc=0、skipped=false，远端目录
  `/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_w3_20261229_020500` 已删 ✓。
- 无 FROZEN.json；唯一 "FROZEN" 文本是 result_matrix 中 oob_hang 分类的 next_step
  描述（非实际事件）✓。
- remote_runner_sha256=`6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`，
  recorded_only=true ✓。
- runner.txt：rc=0/RUNNER_RC=0、LaunchGraphAsync=0 StreamSync=0 DeviceSync=0、1.037 ms、
  ELF 2656B、plan nodes=1、dispatch=2 ✓。
- 笔记 §9 声称与上述证据逐项一致 ✓。

### 已知限制（非阻塞，lead 知悉）

1. health JSON 未含设备型号/版本；M367FC / CP2A.260605.016 是 lead 锁内预检记录，
   不在本证据目录内。
2. W3 分类标签 `(4,5)→A_plus1_B_plus2` 为设计表原文值，未按"相对 B 行号 +2"语义重算
   （R=lane1/lane0=B_used lane1，R=5 对应 B 行 3）；低危，不影响本次 H1 结果
   (4,3)→both_shift_plus1；如需语义一致须先仲裁分类表（笔记 §7.2）。
3. 远端 runner SHA 仅记录、未作执行前门禁（recorded_only=true，笔记 §7.4）；
   Q43/Q45"代码级缺口仍在"判断不变（ledger：runner 脚本仍不校验远端二进制 SHA/存在性）。
4. PASS ≠ 生产可用 / Gate M2：受控单窗事实；W4a/W4b 需另行批准（generator risks）。
5. rows2..7 未定义，仅比较 out[0:4096]；full out 只校验大小（16384B）并保存。
6. W3 仅确认 H1 行偏移（消除 W2 的 A0·B2 等价歧义）；不能区分偏移施加位置
   （A/B/C 描述符）、K>1 行为或 FMA 语义；K=8 未测试。

## 4. 主机侧自检 — PASS（未 `--run`、未触设备）

主仓 `tools/mlvenv/bin/python`，在审计 worktree（fd9a73b）运行；临时只读 symlink
`artifacts`→主仓与 TMPDIR（worktree `out/`，gitignored）用后已删：

- W3 单测 `tools/test_xmnpu_p2_tma_probe_w3.py`：**30/30 OK**（4.083s）。
- 生成器 `tools/xmnpu_p2_tma_probe_w3.py --check`：CHECK OK + strict guard
  **PASS waived=11**（errors=0 warnings=0 infos=0）+ 内置 `--no-waiver` 负向
  **FAIL errors=11** ✓（与证据 guard_summary.txt 一致）。
- runner `tools/xmnpu_p2_tma_probe_w3_run.py --check`：PRECHECK **PASS**（exit 0）；
  `--dry-run`：**PASS**（exit 0，无 adb/su；窗口命令/证据布局输出，脚本形状与证据
  run script 一致：flock + timeout 30 + 同 plan/in/out 参数）。
- W2 旧 plan sha 仍 `2b82b539aa21e5373e925104c0682960893a0542646df9cbada1dc2a95f5e61c`
  （主仓，未被 W3 改动）✓；W2 ELF sha `1b34824c…` 不变 ✓。

## 5. 结论

- **证据可信**：提交范围、证据齐全性、主仓/原件逐字节一致、SHA 验证、数据判读、
  result/health/runner/cleanup 一致性全部复核通过；**未发现 P0/P1 问题**。
- **AB2b 后续判定**：M8N 仍为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W3 单窗 PASS 为受控事实，Gate M2 未达成；
  W3 只确认 H1 行偏移（dispatch=2、K=1 单窗）；f00/f10 语义未解码（G1 高）、
  C box>1 3-desc 无样本（C8 负证据）**仍阻塞**；W4a（dispatch=8 K=1 非线性验证
  d=0..7）需 lead 另行批准。

---
_复核方式：只读离线（git/cmp/sha256sum/python 字节判读/单测与 --check/--dry-run）；
不改代码/证明/主仓，不触设备，不 push；仅新增本笔记。_