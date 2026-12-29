# P2-AB2b M8N/Route A 状态表述一致性审计（Q111，主机只读）

> 2026-12-29；本地 Qwen 子代理，主机只读/离线；不触设备/adb/NPU、不改源码/工具/guard/阈值/现有笔记、不 push；仅新增本笔记。基线 `1e37fd5`（含 Q110）。口径基准：Q105（main `ae40a12`，`notes/xmnpu-p2-ab2b-m8n-production-gap.md` §1/§3/§5）+ Q110（`1e37fd5`，`notes/xmnpu-p2-ab2b-dispatch4-review.md`）。

## 1. 审计结论
- **核心冲突**：多处笔记/文档/SDK 以"生产默认 M8N"/"M8N 仍安全默认"作当前状态，与 Q105/Q110 矛盾——Q105 明确 M8N **探针专用**（无 IR/lowering/CLI opt-in，不能作生产内核），仅作 AB2 f32 固定几何（M=8,K=8,N=512）**opt-in 生产替代候选**；通用 GEMM 生产默认仍 **Route A**（MatMul→1×1 conv f16）。
- **无过度声明**：未发现"AB2 已完整/全部解决/完全解决"（仅用户需求引用与缺口描述）、"M8N 生产可用/生产化完成/Gate M2 达成"（均写 M2 未达成/不宣称生产化）。
- **干净项**：roadmap、`notes/xmnpu-v1-acceptance.md` 无 M8N 生产默认声明；`tools/xmnpu_guard.py` 注释把 M8N 描述为 probe（:861/:868/:4685），无误导；后期 R127+ 集成注（final-report:15、release-notes:22、README:67）已写"Route A 仍默认、M8N 候选仅设计"，与 Q105 一致。

## 2. 必须修正（file:line，按严重度）
**高（状态/结论位断言 M8N 为生产/安全默认）**：
- `notes/xmnpu-ab2b-probe-ledger.md:235,237`（"生产默认 M8N"）；`notes/xmnpu-toolchain-status.md:3335,3346`（"安全默认"）、`:3357`（"生产默认 M8N"）
- `notes/xmnpu-p2-tma-field-hypotheses.md:11`（"生产默认仍 M8N"）、`:48`（"M8N 作生产默认"）
- `notes/xmnpu-p2-ab2b-compiler-production-gaps.md:72,95`；`notes/xmnpu-p2-ab2b-completion-gap-plan.md:41`；`notes/xmnpu-p2-ab2b-w3-result-audit.md:80`；`notes/xmnpu-p2-tma-f00-f10-window-evidence-matrix.md:38`；`notes/xmnpu-p3-sdk-sync-20261229-r121.md:24`
- `docs/final-report.md:9,11`（"安全默认"）、`:13`（"生产默认 M8N"）；`docs/xmnpu-v1.0-release-notes-draft.md:17,18,20`
- `sdk/xmnpu/README.md:105,108`；`sdk/xmnpu/CHANGELOG.md:108`
- `notes/xmnpu-p2-ab2b-prod-alt-dispatch4.md:18`（Q109"已证生产默认"，Q110 已标记、尚未改）
**中（建议/后备位仍断言 M8N 为生产默认，应改"候选"）**：
- `notes/xmnpu-ab2b-probe-ledger.md:234`（"建议 M8N 生产化"）；`notes/xmnpu-p2-ab2b-p0b-next-design.md:42`（"生产默认 M8N/Route A"）；`notes/xmnpu-p2-ab2b-w4a-prerequisites.md:87`、`notes/xmnpu-p2-ab2b-w4a-safety-audit.md:58`（"保留 M8N 为生产默认"）
- SDK 镜像（`sdk/xmnpu/notes/…`、`sdk/xmnpu/docs/…` 同名行）随主笔记修正后需重新同步。

## 3. 无需改（术语歧义/不同语义）
- "未改生产默认行为/guard/阈值"（`notes/xmnpu-p2-rowfallback-closure.md:5,120`；`notes/xmnpu-p3-sdk-sync-20261225-r60.md:7`；`notes/xmnpu-v1-acceptance.md:1269`；`notes/xmnpu-p2-codegen-audit.md:39`）指"未改动生产行为"，非"M8N 为默认"，无需改。
- `notes/xmnpu-ab2b-probe-ledger.md:177,205,250`、`notes/xmnpu-p2-ab2b-completion-gap-plan.md:43`、`notes/xmnpu-p2-ab2b-p0b-device-result.md:3,55` 等已写"受控单窗探针/非生产/禁止写入验收"，与 Q105 一致。

## 4. 建议统一状态口径（引 Q105/Q110/验收）
M8N=已设备验证（单窗 16384B bit-exact，8 节点×dispatch=1×K=8 共享 B）的**探针专用/opt-in 生产替代候选**，未接 IR/lowering/CLI、**非当前生产默认**；通用 GEMM 生产默认仍 **Route A**；M8N 不支持"AB2 全解"/通用 GEMM/Gate M2；最小接入路径=Q105 §3（IR op `gemm_f32_m8k8_ab2b`+lowering+CLI `--gemm-backend`），M1 闭合/M2 未开始；P0-B2' 未验证/未触设备，dispatch=4 候选仅 P0-B2' 失败后备选（Q110）。

## 5. 不应改/待用户决定
- 本次仅新增本笔记；不改 AGENTS/roadmap/验收阈值/判定文件/guard/源码/现有笔记。
- Q101/D1-D9、QA 26 vs 30、AGENTS 计数同步等待用户/lead 决定，不并入本审计（与 M8N/Route A 无直接关系）。
- 修正上述笔记属文档状态更新，建议由 lead/beam 在集成批统一处理（含 SDK 镜像再同步），本审计不代改。