# xmnpu P3/SDK 同步记录（R134，2026-12-29）

## 基线
- main：`82d8120`（R133）
- 集成分支：`ice/batch-r134`（worktree `.worktrees/ice_batch_r134`）
- 本批：仅本地集成，不 push / 不触设备 / 不改验收判定/阈值/AGENTS/roadmap/.gitignore

## Cherry-pick 映射（按序，无冲突）
1. `3ade897` → `04e950a`（qwen/p2-ab2b-p0a-p0d-design-review）：新增 `notes/xmnpu-p2-ab2b-p0a-p0d-design-review.md`（Q93 设计复核，39 行）
2. `5c5d4cc` → `cee4b7f`（beam/p2-ab2b-p0a-p0d-safety-review）：新增 `notes/xmnpu-p2-ab2b-p0a-p0d-safety-review.md`（beam 安全评审，34 行）
3. `a883185` → `9528dae`（qwen/p2-ab2b-p0d-window-audit）：新增 `notes/xmnpu-p2-ab2b-p0d-window-audit.md`（Q94 窗前审计，39 行）
4. `cdb404b` → `acfe9b7`（ds/p2-ab2b-p0a-p0d）：P0-A V1/V3/V2 与 P0-D-safe（B box8）离线实现（生成器/runner/测试/guard/note）
5. `891500d` → `5099619`（ds/p2-ab2b-p0a-p0d）：P0-A plan 绑定修复（Q93），V1/V3 新 plan/SHA/新合同，不复用 B8 plan；V2 --run REFUSED（DEFERRED）

## 集成内容与事实
- **P0-A（V1/V3/V2）离线实现已修**：V1/V3 绑定新 plan/SHA/新合同（不复用 B8 plan）。guard 新增 `AB2B_P0A_PLAN_SHA256`（V1=`20c0c45d…4bdd`、V3=`13ca7a42…7e26`、V2=`141f1609…2c20`，均与 B8 `97540bcb…84fd` 不同）/`AB2B_P0A_ELF_SHA256`（V1=`71789d7c…8f4e`、V3=`1e813f82…9592`、V2=`5a6cbdfc…fcb4`）/marker `P2-AB2b-P0A-V1/V3/V2`；V1 word[49] B f00 `0xF000000000000010`→`0xF00000000001B010`，V3 word[34] A f00 `0xF00000000001B010`→`0xF000000000000010`，V2 word[154] C f10 `0xF100000000001006`→`0xF10000000000100C`（仅目标位翻转）。V2 deferred（`AB2B_P0A_DEFERRED=("V2",)`，`DEVICE_SCHEDULABLE` V1/V3 True、V2 False），runner `--run/--dry-run` 对 V2 拒绝（DEFERRED/NOT SCHEDULABLE）。
- **P0-D-safe（B box8）离线实现已修**：guard 新增 `AB2B_P0D_B8_*`（plan SHA=`b1ac99de…c3d20`、marker `P2-AB2b-P0D-B8`、contract `tma_probe_ab2b_p0d_b8_f32_plan`、template `tma_probe_ab2b_w4b_lite_f32` 复用 W4b-lite ELF `9bda4e7d…`；B box rows 8/`0x4000`/window `[0x8000,0xC000)`、args B box `512,8,1`、dispatch=2）。Q94 独立窗前审计判定：可有条件批准进入单窗候选（与 beam 5c5d4cc 一致），但**最终批准以 ds P0-A 修复落地后复审为准**；本批未触设备、不纳入设备窗结果，**设备结果另行 R135**（若过程中到达也忽略，仅记“结果另行 R135”）。不得把离线 PASS 写成真机 PASS。
- **旧合同/SHA/waiver 不变**：B8 `AB2B_B8_PLAN_SHA256=97540bcb…84fd`/ELF `2c789098…` 未变且 P0-A 不复用；W4B `AB2B_W4B_PLAN_SHA256=258df66f…`/ELF `9bda4e7d…` 未变；P0-B `AB2B_P0B_PLAN_SHA256=610d21f8…6993e` 未变。
- **明确边界**：P0-A V1/V3 离线实现已修（不复用 B8 plan；V2 deferred）；P0-D-safe 离线实现已修且 Q94 判定可有条件单窗候选，但设备结果不在本批；P0-B/原 W4b-lite 设备窗仍暂缓；未解决 f00/f10/C box>1/窗语义；M2 未达；验收 1/2 PASS、3/4 PARTIAL 不变；D1–D9 待用户决定；不得把离线 PASS 写成真机 PASS。不纳入 Q95（进行中）与 ds P0-D-safe 设备窗口结果（另行 R135）；不得声称任何新设备 PASS/FAIL/窗口结果。

## 验证（host-only；worktree `/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r134`，临时只读 symlink 指向 main gitignored 夹具，跑后清理）
- `tools/test_xmnpu_p2_tma_probe_p0a.py`：33/33 PASS（24.098s）
- `tools/test_xmnpu_p2_tma_probe_p0d_b8.py`：31/31 PASS（12.154s）
- `tools/test_xmnpu_guard.py`：214/214 PASS（64.261s，failures=0 errors=0 skipped=0；需 file-level symlink artifacts/xmnpu + mac-analysis + web/fsr4 + tools/mlvenv）
- 旧套件：B8 `test_xmnpu_p2_tma_probe_ab2b.py` 17/17；AB2a `test_xmnpu_p2_tma_probe_a.py` 17/17；M8N `test_xmnpu_p2_tma_probe_m8n.py` 16/16；P0-B `test_xmnpu_p2_tma_probe_p0b.py` 38/38；W4b-lite `test_xmnpu_p2_tma_probe_w4b_lite.py` 39/39；W4a `test_xmnpu_p2_tma_probe_w4a.py` 46/46；W2 `test_xmnpu_p2_tma_probe_w2.py` 18/18；W3 `test_xmnpu_p2_tma_probe_w3.py` 30/30（均 PASS）
- `artifacts/xmnpu/qa/run_local_tests.py`：30/30 PASS（real 38.3s，user 159.72s，sys 7.33s，FAILS: []；QA=/tmp/r134_qa；需 symlink tools/fsr4/tests + web/fsr4 + tools/npu/out/xmnpu_kgraph_run）
- `git diff --check`：通过

## 文档/SDK
- 镜像到 `sdk/xmnpu/notes/`：`xmnpu-p2-ab2b-p0a-p0d-design-review.md`（Q93）、`xmnpu-p2-ab2b-p0a-p0d-safety-review.md`（beam）、`xmnpu-p2-ab2b-p0d-window-audit.md`（Q94）、`xmnpu-p2-ab2b-p0a-p0d.md`（ds P0-A/P0-D note）。
- 根+SDK 同步：README/CHANGELOG、docs/final-report、docs/xmnpu-v1.0-release-notes-draft（R134 事实补注）、notes/xmnpu-toolchain-status.md（§188）、notes/xmnpu-v1-acceptance.md（事实补注）、本同步记录（根+SDK）。
- 未改：AGENTS.md / roadmap / .gitignore / 验收判定 / 阈值 / 默认行为；未触设备；未 push。

## 文档计数（`tools/xmnpu_doc_counts.py --json`）
（见下方 JSON）
```json
{
  "counts": {
    "notes_md": {"source": "os.scandir(notes/) 顶层，仅 *.md 文件", "value": 548},
    "notes_top_level_files": {"source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）", "value": 551},
    "sdk_xmnpu": {
      "disk": {"count": 1057, "file_bytes": 25217765, "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）", "status": "ok"},
      "du": {"du_bytes": 25272735, "source": "du -sb /vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r134/sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）", "status": "ok"},
      "tracked": {"count": 1053, "file_bytes": 25194806, "source": "git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和", "status": "ok"}
    },
    "tools_top_level_py": {"source": "os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）", "value": 369}
  },
  "extra_dirs": {},
  "root": "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r134",
  "schema_version": 1
}
```
