# xmnpu 项目计数校验工具（P4 / 任务 Q8）

> 只读工具，用于核对文档/报告里反复出错的「tools/notes/SDK 计数与字节口径」。
> 本笔记只描述工具本身；不修改 README/toolchain/acceptance/SDK 同步文件，不改既有测试或代码。

## 1. 用途与背景

文档与报告里多次出现项目计数/字节数不一致（例如 `sdk/xmnpu` 一会儿是「1575 文件 / 约 300MB」，
一会儿又是「843 文件 / 21MB」）。根因是**口径混用**：git 跟踪文件数 ≠ 磁盘全部文件数 ≠ `du` 字节数，
而 `sdk/xmnpu/artifacts/`、`out/` 等构建产物被 gitignore，只进磁盘口径、不进 git 口径。

`tools/xmnpu_doc_counts.py` 把这些口径**分开、标注来源、稳定输出**，供文档引用时逐项核对，
避免再凭记忆写数。工具**严格只读**：不修改/创建/删除任何文件，仅调用只读的 `git ls-files`、`du -sb`
子进程（且先做可用性探测）。

## 2. 统计口径（关键）

每个字段在 JSON 中都带 `source` 标注口径来源。三类 `sdk/xmnpu` 口径务必区分：

| 口径 | 字段 | 含义 | 来源 |
|---|---|---|---|
| git 跟踪 | `sdk_xmnpu.tracked.count` / `.file_bytes` | 仅 **git 索引中跟踪**的文件数与字节和 | `git ls-files -z -- sdk/xmnpu` + `os.stat` st_size 求和 |
| 磁盘全部 | `sdk_xmnpu.disk.count` / `.file_bytes` | 磁盘上**全部**文件（递归，含 gitignore 产物） | `os.walk(sdk/xmnpu)`，不含目录；st_size 求和 |
| du 磁盘 | `sdk_xmnpu.du.du_bytes` | `du -sb` 表观字节（**含目录 inode 大小**） | `du -sb sdk/xmnpu` |

**为什么数字会不同（实测示例，活仓库会变；2026-12-28 Round 110 集成后实测快照，worktree `ice/batch-r110`）：**

- **tracked < disk**：`sdk/xmnpu/artifacts/`、`out/` 等被 `.gitignore` 排除（仓库根 `.gitignore` 的
  `artifacts/`、`out/` 规则在任意层级生效）。主仓实测（sdk/xmnpu，Round 108 快照）：tracked 870 文件 / 21,816,947 B，
  disk 1,602 文件 / 300,230,310 B——差的约 732 文件 / 约 278MB（278,413,363 B）就是被 gitignore 的构建产物。
  **worktree 检出只含 tracked 文件**，故 worktree 里 tracked 与 disk 通常接近（差异主要来自未跟踪本地文件）。Round 110 worktree（提交前 `--json` 实测）：`tools_top_level_py=323`、`notes_md=426`、`notes_top_level_files=429`；`sdk_xmnpu.tracked count=881 file_bytes=22060033`、`sdk_xmnpu.disk count=893 file_bytes=22206511`、`sdk_xmnpu.du du_bytes=22250851`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径；commit/ff 后以 main 实测为准）。
- **du_bytes ≥ disk.file_bytes**：`du -sb` 额外计入每个目录 inode 的表观大小（通常每目录数 KB），
  所以 `du_bytes` 比纯文件字节和大一点。主仓实测（R108）disk.file_bytes ≈ 300,230,310、du_bytes ≈ 300,298,412，
  差约 67KB 即目录 inode 开销。**`du_bytes` 字段名固定，不复用 `file_bytes`。**
- **文件字节 = st_size（表观大小）**：符号链接解析到目标大小；`sdk/xmnpu` 实测无符号链接，
  此时 `os.walk` 文件数与 `find -type f` 一致。若存在符号链接，`os.walk` 会把链接计入文件、
  `find -type f` 不计，二者会有差异（工具按 `os.walk` 口径，已在 source 标注）。

`tools` / `notes` 口径：

- `tools_top_level_py`：`root/tools` **顶层** `*.py` 文件数（非递归；大小写敏感，与 glob `*.py` 一致；
  指向文件的符号链接计入，目录不计）。注意 `tools/mlvenv` 是指向主仓的符号链接（目录），不计入。
- `notes_md`：`root/notes` 顶层 `*.md` 文件数。
- `notes_top_level_files`：`root/notes` 顶层**全部**文件数（任意扩展名，非递归，不含子目录）。
  例：主仓 notes 顶层有 410 个 `.md` 加 3 个 `.txt`（`mida_elf_names.txt`、`xnnl_exports.txt`、
  `xnnl_exports_flat.txt`），故顶层全部文件数比 `.md` 数多 3。

## 3. CLI 用法

```bash
# 默认 root = 脚本所在 tools/ 的上一级目录（即仓库根）
tools/mlvenv/bin/python tools/xmnpu_doc_counts.py            # 人类可读
tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --json     # 稳定 JSON（键排序、无时间戳）

# 指定根目录（例如核对主仓）
tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --root "/vol1/1000/DeepSeek 工作区/小米Pad项目" --json

# 额外统计一个目录（可重复；同样给 tracked/disk/du 口径）
tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --extra-dir docs=/path/to/docs --json

# 与期望 JSON 逐项比对
tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --expected expected.json
```

**退出码：** `0` = 正常（或 `--expected` 一致）；`1` = `--expected` 不一致（打印逐项差异）；
`2` = 错误（缺目录 `missing_directory`、git 真实失败 `git_failure`、无效 expected `invalid_expected`、
非法参数 `bad_args`）。错误信息为结构化（stderr 人类可读；`--json` 时 stdout 附 `{"error":{...}}`）。

**只读保证：** 仅 `os.scandir`/`os.walk`/`os.stat` 与只读子进程（`git ls-files`、`du -sb`）；
不写任何文件、不刷新 git 索引、不产生 `__pycache__`（仅标准库导入）。测试以「运行前后文件清单与哈希
不变」验证此保证。

**unavailable 语义（不猜测）：** 无 `git` 可执行文件或不在 git 仓库 → `tracked.status="unavailable"`；
无 `du` 或 `du` 失败 → `du.status="unavailable"`。磁盘口径为纯 Python，不依赖 git/du。

## 4. 输出示例

`--json`（worktree 实测快照，2026-12-28 Round 109；活仓库数字会变动，仅作格式参考）：

```json
{
  "counts": {
    "notes_md": {"source": "os.scandir(notes/) 顶层，仅 *.md 文件", "value": 418},
    "notes_top_level_files": {"source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）", "value": 421},
    "sdk_xmnpu": {
      "disk": {"count": 870, "file_bytes": 21816947, "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）", "status": "ok"},
      "du": {"du_bytes": 22061459, "source": "du -sb …/sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）", "status": "ok"},
      "tracked": {"count": 870, "file_bytes": 21816947, "source": "git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和", "status": "ok"}
    },
    "tools_top_level_py": {"source": "os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）", "value": 319}
  },
  "extra_dirs": {},
  "root": "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r108",
  "schema_version": 1
}
```

## 5. expected JSON 示例与比对

`--expected FILE` 加载期望 JSON 逐项比对：一致退出 `0`，不一致退出 `1` 并打印差异
（差异路径与 JSON 结构一致，如 `counts.sdk_xmnpu.disk.count`）。期望文件可为**完整输出**或
**仅 `counts` 子集**（只比对期望中出现的键）；`root` 字段随环境变化，比对时忽略。

生成期望文件（推荐，避免手抄出错）：

```bash
tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --json > expected.json
tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --expected expected.json   # 应退出 0
```

最小额外期望示例（只核对 sdk tracked 与 disk 的关系）：

```json
{
  "counts": {
    "sdk_xmnpu": {
      "tracked": {"status": "ok"},
      "disk": {"status": "ok"}
    }
  }
}
```

带 `--expected` 且 `--json` 时，stdout 输出合并对象 `{"result": <完整结果>, "expected_match": bool, "diffs": [...]}`。

## 6. 限制与未做项

- **严格只读**：工具不会自动修正/同步任何文档或 SDK 文件；计数差异需人工据实更新文档。
- **不合并 gitignore 产物**：`tracked` 口径只反映 git 索引；`sdk/xmnpu/artifacts/`、`out/` 等构建产物
  只在 `disk`/`du` 口径出现，工具不会把它们「算进」tracked，也不会替你做清理。
- **不遍历大目录**：只遍历 `tools/`（顶层）、`notes/`（顶层）、`sdk/xmnpu`（递归）及 `--extra-dir` 指定目录；
  不会扫描 `models/`、`rom/` 等大目录。`sdk/xmnpu` 约 300MB/1599 文件，递归遍历可接受。
- **活仓库数字会变**：多代理并行时计数随提交变化；本笔记数字均为快照示例，引用前请用复现命令重新生成。
- **符号链接**：`sdk/xmnpu` 实测无符号链接；若未来出现，`disk` 按 `os.walk` 口径计入链接（解析到目标大小），
  与 `find -type f` 可能有差异，已在 source 标注。
- **未做**：不写历史趋势/差异告警阈值、不集成 CI、不改任何既有文档口径（超出 Q8 范围，保持稳健简单）。

## 7. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r108"
tools/mlvenv/bin/python -m py_compile tools/xmnpu_doc_counts.py          # 编译检查
tools/mlvenv/bin/python tools/test_xmnpu_doc_counts.py                   # 自包含测试（15 项）
tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --json                 # worktree 实测
tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --root "/vol1/1000/DeepSeek 工作区/小米Pad项目" --json  # 主仓口径
```

## 8. 测试计数

`tools/test_xmnpu_doc_counts.py` 自包含（临时目录构造 tools/notes/sdk 结构，含临时 git repo 校验
tracked/untracked 区分），共 **15 项**，全部 PASS：

1. `test_top_level_ext_matching` — 顶层扩展名匹配（大小写敏感、目录不计）
2. `test_counts_basic` — tools/notes/disk 基础计数
3. `test_unavailable_when_git_du_missing` — git/du 不可用 → unavailable（disk 仍可用）
4. `test_tracked_vs_disk_git_repo` — 临时 git repo 中 tracked(1) < disk(2)
5. `test_expected_match` — `--expected` 完整/子集匹配（退出 0）
6. `test_expected_mismatch` — `--expected` 不一致（退出 1，差异路径正确）
7. `test_expected_invalid` — 无效 expected（非法 JSON/非对象/不存在 → 退出 2）
8. `test_missing_directory` — 缺目录/根不存在（退出 2）
9. `test_bad_extra_dir_format` — 非法 `--extra-dir`（退出 2）
10. `test_json_stability` — 两次运行字节一致、键排序、无时间戳
11. `test_readonly` — 运行前后文件清单与哈希不变、无 `__pycache__`
12. `test_extra_dir_outside_repo` — 额外目录（仓库外）disk 计数、tracked unavailable
13. `test_extra_dir_inside_repo_tracked` — 额外目录（仓库内）tracked/disk 区分
14. `test_api_matches_cli` — API `collect_counts` 与 CLI `--json` 输出一致
15. `test_real_repo_smoke` — 真实仓库 smoke（仅断言一致性关系/非零，不写死当前计数）

运行：`tools/mlvenv/bin/python tools/test_xmnpu_doc_counts.py`（退出 0 = 全过）。

---
_最后更新：2026-12-28（Round 109 集成时按实测更新示例快照计数：tools 319、notes 418/421、sdk tracked/disk 881、file_bytes 22,017,791、worktree du 22,061,459；Round 108 主仓磁盘快照 1,602 文件 / 300,230,310 B、du 300,298,412 B 见 R108 记录；工具语义未改）。_