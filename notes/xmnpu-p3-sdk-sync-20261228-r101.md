# Round 101：Q8 文档计数校验工具集成（只读计数工具 + 15 项测试）、ULP smoke 测试环境缺陷修复与 SDK 同步记录（2026-12-28，flash/integrate-r101）

> 日期：2026-12-28 · 分支/worktree：`flash/integrate-r101`（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r101`） · 基线 main `a9fd0a8`（Round 100 校准提交） · TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r101` · **仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不改验收口径/guard/preflight/阈值/默认行为/ELF/内核库/模型注册表结论。

## 1. 背景与集成

- 源分支：`qwen/doc-count-tool` @ `754768c`（父 `4776ac4`，均基于当时 main；不含 R100 内容）。本轮只 cherry-pick 两个提交：
  - `4776ac4` → 本 worktree `34d04aa`：新增只读计数工具 `tools/xmnpu_doc_counts.py`（488 行）与自包含测试 `tools/test_xmnpu_doc_counts.py`（401 行，15 项），2 files +889/-0；
  - `754768c` → 本 worktree `55b4f3e`：新增 `notes/xmnpu-p4-doc-count-tool.md`（172 行），1 file +172/-0。
  - 两提交均无冲突自动应用；**未带源分支基线历史**；保留 main `a9fd0a8` 的 R100 全部内容（Q7 校验脚本/记录、R99 计数更正、R98 等）。
- 本轮另增测试环境缺陷修复提交 `97fb042`：**仅改 `tools/test_xmnpu_ulp_report.py::test_real_repo_smoke`（1 file +41/-4）**，非源分支内容；`tools/xmnpu_ulp_report.py` CLI 主逻辑**未改**。
- 复核：Q8 两提交 diff vs `a9fd0a8` 恰为 3 files +1061/-0（`tools/xmnpu_doc_counts.py` 488、`tools/test_xmnpu_doc_counts.py` 401、`notes/xmnpu-p4-doc-count-tool.md` 172）；无其它源码/测试/配置改动；`xmnpu_lowering.py`/`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为/模型注册表结论未改。
- 本轮集成后、文档/SDK 同步前的核验 diff vs `a9fd0a8` = 4 files +1102/-4（Q8 3 文件 + ULP 测试 1 文件）。

## 2. 本轮改动

- `tools/xmnpu_doc_counts.py`（新增，488 行，仅标准库、**严格只读**）：
  - 把反复混用的三套口径分开输出并标注 `source`：`sdk_xmnpu.tracked`（`git ls-files -z -- sdk/xmnpu` + `os.stat` st_size）、`sdk_xmnpu.disk`（`os.walk(sdk/xmnpu)` 递归全部文件，含 ignored 产物）、`sdk_xmnpu.du`（`du -sb sdk/xmnpu`，含目录 inode 开销）；另统计 `tools_top_level_py`（`tools/` 顶层 `*.py`）、`notes_md`（`notes/` 顶层 `*.md`）、`notes_top_level_files`（`notes/` 顶层全部文件）。
  - CLI：`--json`、`--root`、`--extra-dir`（可重复）、`--expected`；退出码 0 正常/一致、1 expected 不一致、2 错误（`missing_directory`/`git_failure`/`invalid_expected`/`bad_args`）；无 git/du 时 `status="unavailable"` 不猜测；JSON 键排序、无时间戳、两次运行字节一致。
  - 不写任何文件、不刷新 git 索引、不产生 `__pycache__`（测试以运行前后文件清单与哈希不变验证）；不改任何既有文档/工具语义。
- `tools/test_xmnpu_doc_counts.py`（新增，401 行）：**15/15 PASS**，覆盖顶层扩展名匹配、tools/notes/disk 计数、git/du 不可用 unavailable、临时 git repo tracked<disk、`--expected` 完整/子集/不一致/无效、缺目录、非法 `--extra-dir`、JSON 稳定性、只读保证、仓库外/仓库内 extra-dir、API 与 CLI 一致、真实仓库 smoke（只断言一致性关系，不写死当前计数）。
- `notes/xmnpu-p4-doc-count-tool.md`（新增，172 行）：记录工具用途、三口径定义、CLI/expected 示例、限制与复现命令。**Q8 原稿示例计数为旧快照**（worktree 394 md/397 files、tools 306、sdk 843/21,122,176 B、du 21,163,476 B；正文 845/1577/843/732/278MB、299595560/299662108）；R101 按本轮实测快照修正示例数字并保留「活仓库会变、引用前重新生成」的提醒，**工具语义与描述不变**。
- **ULP smoke 测试环境缺陷修复（仅测试健壮性，非产品语义/验收变化）**：
  - 根因（lead 复核 R100 发现）：`tools/test_xmnpu_ulp_report.py::test_real_repo_smoke` 用 `os.walk(ROOT)` 收集前 5 个 `.npy/.npz` 并直接取 `found[0]` 自对拍、不带 `--npz-key`；main 首个候选 `artifacts/xmnpu/fsr402_scale/ref_480x360_seed0.npz` 是 30 key 的多 key npz（含 `input`/`output`/`passNN`/`meta`），CLI 按设计返回 `rc=2`（`npz_ambiguous_key`），使 main 上 `test_xmnpu_ulp_report.py` 为 1/23 失败。worktree 的 `artifacts` 是符号链接、`os.walk` 默认不跟随，故此前显示 SKIP 而未暴露。
  - 修复（`97fb042`）：对候选逐个尝试，`.npz` 用 `np.load(..., allow_pickle=False)` 后**确定性选 key**（`input` 存在则 `input`，否则字典序首个 key）；仅多 key 时传 `--npz-key <key>`（单 key 仍不传），非 float/空/不可读候选跳过；全部不合格打印明确 `SKIP` 返回；自对拍仍断言 `status=="ok"` 且 `max_ulp==0`。**未修改 `tools/xmnpu_ulp_report.py`**，CLI 对多 key npz 缺 `--npz-key` 仍按原语义 `rc=2`。
  - 验证：main 真实环境（`artifacts/xmnpu/fsr402_scale/*.npz` 在盘）23/23 PASS，日志含 `INFO real_repo_smoke: multi-key npz ref_480x360_seed0.npz -> --npz-key input`；worktree 无 npz（`artifacts` symlink）明确 SKIP 并 23/23 PASS；ff 到 main 后的真实环境回归再次 23/23 PASS（见 §4/§5）。
- 文档/SDK：`README.md`（Round 101 节）、`notes/xmnpu-toolchain-status.md` §155、`notes/xmnpu-v1-acceptance.md` 顶部 Round101 注（**口径/结论不改**）、本记录；`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；SDK 镜像新增 Q8 工具/测试/note、本同步记录，更新 `tools/test_xmnpu_ulp_report.py`、`notes/xmnpu-p4-doc-count-tool.md`（计数修正）、toolchain/acceptance 镜像。

## 3. 复审要点（工具与修复性质、限制保留）

- Q8 计数工具**严格只读**：只做 `os.scandir`/`os.walk`/`os.stat` 与只读子进程（`git ls-files`、`du -sb`）；不自动修正/同步文档；不合并 gitignore 产物；计数随活仓库变化，文档引用须以实测为准。
- 三口径不得混用：`tracked`（git 索引，仅跟踪文件）≠ `disk`（磁盘递归全部文件，含 ignored `sdk/xmnpu/artifacts/`、`out/`）≠ `du`（表观字节，含目录 inode，通常略大于 `disk.file_bytes`）；worktree 只有 tracked 文件，故 worktree 中 `tracked == disk`。
- **ULP smoke 修复仅为测试环境/健壮性修复**：只让既有测试在主仓有多 key npz 的真实环境中不再误报 `npz_ambiguous_key`；不改变 ULP 严格诊断结论（全量 strict 仍 Fail、atol 门禁 Pass、Path C 口径不变），不改变 CLI 语义/阈值/guard/preflight/默认行为，不宣告新 PASS。
- Q8 笔记内旧快照计数修正仅为文档计数校准（不改工具代码/语义）；实际工作树在 Q8 交付后为 308 tools（基线 306 + 2）、notes 在 R101 同步后为 399 md / 402 files；Q8 完成消息中的 `notes_md=394` 是旧快照（见 §6）。
- 未做：`sdk/xmnpu/artifacts` 等 ignored 产物清理（不在本仓 tracked 范围）；未修改 `tools/xmnpu_ulp_report.py`；未新增计数 CI/阈值告警；未触设备/adb/su/NPU。

## 4. 证据与验收状态

- 验收状态沿用 R100/ULP Path C 结论：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标；原 23 注册表 22 device_pass = 17+5。**验收口径/证据结论不变。**
- `tools/test_xmnpu_doc_counts.py` **15/15 PASS**（TMPDIR `.tmp_flash_r101`；日志 `doc_counts.log`）。
- `tools/xmnpu_doc_counts.py --json` 自检：与 `find`/`git ls-files` 独立计数一致（见 §6）。
- `check_device_queue_evidence.py` RC=0（15/15 PASS、健康 47 条、boot_id 唯一、QUEUE_EXIT=0；未改 Q7 证据源）。
- `test_xmnpu_ulp_report.py`：main 真实环境（有 30-key npz）**23/23 PASS**（多 key 走 `--npz-key input`）；worktree 无 npz **SKIP + 23/23 PASS**。
- 其余主机回归全部 RC=0（见 §5）。

## 5. 主机回归

- TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r101`；fixtures（`models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4）仅临时只读逐文件 symlink，跑后删除；测试写入的 `models/reports/p4_robustness.json` 已 `git checkout --` 还原；无漏入提交的 symlink/tmp/onnx/npz/__pycache__。
- **48 条目（47 个测试脚本 + py_compile）全部 RC=0**：doc_counts 15/15、checker 15/15、gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、QA 26/26、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、bcast_old 16、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23（worktree SKIP）/23（main 真实 npz）、e2e_registry 5、e2e_model 29。
- 另：`py_compile` 编译 `tools/xmnpu_doc_counts.py`、`tools/test_xmnpu_doc_counts.py`、`tools/xmnpu_ulp_report.py`、`tools/test_xmnpu_ulp_report.py`、`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_gemm_transa.py` RC=0；`find`/`git ls-files` 独立计数见 §6。
- 环境：`tools/mlvenv/bin/python`；非设备；日志 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r101/logs/`（摘要 `summary.log`）。

## 6. 计数（tracked / disk / du 分口径，`tools/xmnpu_doc_counts.py --json` 实测）

- worktree 实测（R101 文档/SDK 同步后）：根 `tools/*.py` **308**（基线 `a9fd0a8` 306 + Q8 2）；根 `notes/*.md` **399**（基线 397 + Q8 笔记 1 + 本同步记录 1），`notes/` 顶层共 **402** 文件（基线 400 + 2）；`sdk/xmnpu` tracked **852** files / **21,311,875** B（基线 848 / 21,233,115 B + Q8 工具/测试/note 与新同步记录 4 个新文件 + 更新 5 文件）；`du -sb sdk/xmnpu` **21,353,701** B；worktree `find sdk/xmnpu -type f` **852**（tracked == disk，无 ignored 残留）。
- 基线 main `a9fd0a8`（R100 校准）：根 tools 306 py、notes 397 md / 400 files；`git ls-files sdk/xmnpu` 848 files / 21,233,115 B；`du -sb sdk/xmnpu` 21,274,735 B；主仓（含 ignored artifacts）`find sdk/xmnpu -type f` 1,580 files / 299,646,478 B、`du -sb` 299,713,220 B。
- 主仓 main ff 后实测（`/vol1/1000/DeepSeek 工作区/小米Pad项目`）：根 `tools/*.py` **308**；根 `notes/*.md` **399** / `notes/` **402** 文件；`git ls-files sdk/xmnpu` **852** files / **21,311,875** B；`find sdk/xmnpu -type f` **1584** files / **299,725,238** B；`du -sb sdk/xmnpu` **299,792,186** B；`git status` clean。
- 独立核对：`tools/xmnpu_doc_counts.py --json` 的 `tools_top_level_py` == `find tools -maxdepth 1 -type f -name '*.py' | wc -l`、`notes_md` == `find notes -maxdepth 1 -type f -name '*.md' | wc -l`、`notes_top_level_files` == `find notes -maxdepth 1 -type f | wc -l`、`sdk_xmnpu.tracked.count` == `git ls-files sdk/xmnpu | wc -l`、`sdk_xmnpu.disk.count` == `find sdk/xmnpu -type f | wc -l`；字节与 `find -printf '%s\n' | awk` / `git ls-files -z | xargs -0 stat -c %s` / `du -sb` 一致（见日志 `counts_*.log`）。
- Q8 旧快照说明：Q8 交付时 worktree 实测为 notes 398 md / 401 files、tools 308、sdk 848/21,233,115 B（Q8 工具/测试/note 尚未镜像到 SDK 前的 sdk 口径），Q8 完成消息里的 `notes_md=394` 更早且已过期；本同步把 Q8 笔记中的示例快照更新为 R101 实测值，并以本工具为准。
- 提交链：`a9fd0a8 → 34d04aa`（cherry-pick `4776ac4`）`→ 55b4f3e`（cherry-pick `754768c`）`→ 97fb042`（ULP smoke 测试修复）`→ 文档/SDK 同步提交` `→ 校准提交（本节计数，HEAD）`。

## 7. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。
- 未改 `tools/xmnpu_ulp_report.py` CLI 语义；未改编译器/内核/ELF/plan/guard/preflight/阈值/默认行为/验收口径/模型注册表结论。
- ULP smoke 修复仅解决测试在多 key npz 环境下的选 key 问题；对无法确定 float key/非 float/空数组的候选明确 SKIP，不静默放宽被测语义。
- Q8 计数工具只读、不自动改文档；计数为快照，后续提交后需重新生成；ignored 产物仍只在 `disk`/`du` 口径出现。
- 主仓仅 `git merge --ff-only`（不 push）；ff 后确认 worktree 与 main 均为 clean。
