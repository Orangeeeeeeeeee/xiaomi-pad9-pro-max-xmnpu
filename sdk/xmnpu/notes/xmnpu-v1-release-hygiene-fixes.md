# xmnpu v1.0 发布卫生修复（Q83）

> 基线 main `6568c9f`（R129）；分支 `qwen/v1-release-hygiene-fixes`；2026-12-29；主机离线，未触设备/未 push，未改代码/.gitignore/验收/AGENTS/roadmap/README。落实 Q82 审计（`bd4e749` 之 `notes/xmnpu-v1-release-hygiene-audit.md`）中已明确的两项低风险修复，其余建议不实施。

## 1. P1：onfix CSRF token 掩码
- `sdk/docs/onfix_1063667.html`（482 行归档页，onfix.cn 固件页快照）含 2 处 40 字符会话级 CSRF token，均替换为 `[REDACTED]`；文件结构/其余内容不变（diff 恰 2 行，482 行不变）：
  - 行 6 `<meta name="csrf-token" content="…">` → `content="[REDACTED]"`
  - 行 462 JS 上报接口 `_token: '…'` → `_token: '[REDACTED]'`（同类 token，本轮排查一并掩码）
- 修后验证：`git grep -n -i 'csrf[_-]*token'` 全仓仅行 6 且值为 `[REDACTED]`；文件内 token/secret/session/auth 关键词扫描仅剩结构性残留；≥32 字符长串均为公开 URL（jquery/font-awesome 路径）与百度统计公共站点 ID（`hm.baidu.com/hm.js?…`，非凭据），不掩码。真实 token 值未写入本笔记/commit message。

## 2. P2-①：SDK notes 镜像漂移同步（Q82 列 6 项，实测 4 项漂移）
| root note | Q82 称 | 实测（基线 6568c9f） | 处理 |
|---|---|---|---|
| xmnpu-general-compiler-roadmap.md | 漂移 | 行 113 资源风险勘误段未镜像（114=114 行） | 已同步，cmp IDENTICAL |
| xmnpu-mimo-xiaoai-assets-inventory.md | 漂移 | SDK 缺行 2「性质」注（119 vs 118 行） | 已同步，cmp IDENTICAL |
| xmnpu-p1-layernorm-{decomp,lowering,ncl1d}.md | 漂移 | 3 篇 root↔SDK md5 全同 | 误报，跳过 |
| xmnpu-p1-negabs-layouts.md | 漂移 | root↔SDK md5 同 | 误报，跳过 |
| xmnpu-p3-sdk-sync-20261228-r109.md | 漂移 | SDK 缺 §7 复核准注（90 vs 82 行） | 已同步，cmp IDENTICAL |
| xmnpu-v1-release-matrix.md | 漂移 | SDK 缺 §9 勘误段（109 vs 101 行） | 已同步，cmp IDENTICAL |
- 差异均为 root 侧勘误/追加段；SDK 镜像同步为与 root 逐字节一致（cmp 8/8 通过）；root notes 本身未改；未镜像 Q82 审计笔记或其他文件。

## 3. 验收命令（提交后口径）
```bash
cd ".worktrees/qwen_release_hygiene_fixes"
git grep -n -i 'csrf[_-]*token'                          # 仅行 6，值 [REDACTED]
git show --numstat HEAD -- sdk/docs/onfix_1063667.html   # 2  2（本提交恰改 2 行）
for f in xmnpu-general-compiler-roadmap.md xmnpu-mimo-xiaoai-assets-inventory.md \
         xmnpu-p1-layernorm-decomp.md xmnpu-p1-layernorm-lowering.md \
         xmnpu-p1-layernorm-ncl1d.md xmnpu-p1-negabs-layouts.md \
         xmnpu-p3-sdk-sync-20261228-r109.md xmnpu-v1-release-matrix.md; do
  cmp "notes/$f" "sdk/xmnpu/notes/$f" || echo "DIFF: $f"; done   # 无输出=全一致
git status --short                                       # 空（工作树干净）
```

## 4. 剩余未处理项（不在本轮范围）
- `sdk/xmnpu/README.md:1` 标题仍「SDK 快照 2026-12-25 · Round 65」（Q79 P2-①/Q82 P2-②）→ 待 Q81 或 R130 处理；R130 落地后需复核。
- 主工作区未跟踪项（.worktrees/、.review_wt/、_tmp_reduceanyd_ice/、androguard.log、.tmp_qwen_ln/、.worktrees/_tmp/）建议加入 .gitignore（Q82 P2-③）→ 未实施（本轮不改 .gitignore、未 git add -f）。
- tools 镜像 ~78 文件缺口（Q82 P2-④，Q79 已知区域）→ 待 lead 决定是否有意排除。
- Q78 D2/D7 决策项（QA runner/设备证据 gitignored、golden npz 未跟踪、SDK 缺 models/）→ 本轮不重裁。
- 本轮基线不含 R130 文档改动。

## 5. 边界
- 仅主机/离线；未触设备/adb/su/NPU；未 push；未改代码/.gitignore/验收/AGENTS/roadmap/README；仅改动上述 5 文件并新增本笔记。