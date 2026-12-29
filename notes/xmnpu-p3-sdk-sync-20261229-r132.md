# xmnpu R132 P3 SDK/文档同步记录（2026-12-29）

- 分支：`ice/batch-r132`（worktree `.worktrees/ice_batch_r132`）
- 基线：main `b79b873`（R131：Q82–Q87 文档/SDK/计数同步，host-only；QA 30/30）
- R132：本批 cherry-pick 集成 + docs/notes/SDK 镜像同步，hash 见本文 git 段（ff 后 main hash 亦见回报）
- 设备：**未触设备/未 push**；仅主机/离线

## 纳入（cherry-pick，按序；commit 5 有 guard 冲突已解）
- `505f8d7`（qwen/p2-tma-vendor-decode）→ `593bc3e`：`notes/xmnpu-p2-tma-vendor-decode.md`（Q88，厂商 NPU 运行时库静态逆向 TMA 描述符解码）
- `ea5fb7c`（qwen/p2-tma-vendor-function-decode）→ `a68c882`：`notes/xmnpu-p2-tma-vendor-function-decode.md`（Q89，MIBoxTmaLsArgs 布局/窗口字低32=基址[强推断]/f10 bits3:1=setup 模式等；对 P0 探针影响评估）
- `e6aa867`（ds/p2-ab2b-p0b-cbox2）→ `da970ab`：P0-B（C box2 plan-only）离线实现（`tools/xmnpu_p2_tma_probe_p0b.py`、`tools/xmnpu_p2_tma_probe_p0b_run.py`、`tools/test_xmnpu_p2_tma_probe_p0b.py`、`tools/xmnpu_guard.py` 新合同 `tma_probe_ab2b_p0b_cbox2_f32`/`_plan`+8 PLAN_AB2B_P0B_*、`notes/xmnpu-p2-ab2b-p0b-cbox2.md`）
- `a3bae01`（beam/p2-ab2b-p0b-review）→ `8da8ff8`：`notes/xmnpu-p2-ab2b-p0b-safety-review.md`（beam 安全评审）
- `97b3b39`（ds/p2-ab2b-w4b-lite）→ `36685f1`：W4b-lite（dispatch=2,K=2，B box2）离线实现（`tools/xmnpu_p2_tma_probe_w4b_lite.py`、`tools/xmnpu_p2_tma_probe_w4b_lite_run.py`、`tools/test_xmnpu_p2_tma_probe_w4b_lite.py`、`tools/xmnpu_guard.py` 新合同 `tma_probe_ab2b_w4b_lite_f32`/`_plan`+8 PLAN_AB2B_W4B_*、`notes/xmnpu-p2-ab2b-w4b-lite.md`）
- `0566b9d`（beam/p2-ab2b-w4b-lite-review）→ `692eab2`：`notes/xmnpu-p2-ab2b-w4b-lite-safety-review.md`（beam 安全/语义评审）

## 未纳入（明确）
- **Q90 未入本批**（分支 `qwen/p2-tma-vendor-decode-review`，`2be7ad2`，独立复核 Q89；将另批集成）。后续批次需据 Q90 重排/重审设备窗。
- 不纳入任何设备运行结果；不触设备。

## Q90 后状态注记（关键；不改写历史评审原文）
- Q90（未入本批，`2be7ad2`）将 Q89 “窗口字低32=基址”由[强推断]降为**[待证/推断]**，并指出：若低32=基址且窗 size 固定（C box1 窗 `[0x4000,0x4800)` size=0x800），则 P0-B 的 C box2 `0x1000>0x800` 存在溢出风险；原 W4b-lite 的 B 窗 `[0x8000,0x9000)` 亦需在同一语义下重审。
- 因此：P0-B/W4b-lite 的**离线实现与 beam 安全评审批复已完成（在先）**，但其**设备窗暂缓、未批准**（Q90 后需另批重排/复核）。**本批未触设备、不宣称 PASS/设备验证**；离线 plan/工件可存在但**不作生产/验收依据**。a3bae01/0566b9d 历史评审文本保持原文不改。
- Q88/Q89 的窗口低32=基址为强推断/待 Q90 独立复核（Q90 已给出降级结论，本批仅记录该状态，不纳入 Q90 原文提交）。C box>1、f00/f10 精确语义仍未解；P0-B/W4b-lite 尚无设备证据。
- 要求顺序仍为 P0-B 先于 P0-D（W4b-lite）；两者任一单窗均需 Q90 结论落地后的 lead 批准后方可实施。D1–D9 待决不变；**不宣称 M2/v1.0 达成**。

## guard 冲突处理（commit 5 / `97b3b39`）
- 冲突文件：仅 `tools/xmnpu_guard.py`（P0-B 与 W4b-lite 均在同一 96e31f1 基线插入新合同）。
- 处理：按 hunk 合并两套新合同/常量/错误码/登记——保留 `tma_probe_ab2b_p0b_cbox2_f32` 与 `tma_probe_ab2b_w4b_lite_f32` 两条 TEMPLATE_CONTRACTS；保留两套 plan-contract/SHA/args/launch 常量块；保留 template 分发中 P0-B（复用 B8 checker）与 W4b-lite（自身 checker）两分支。**未删除/放宽任何旧合同、旧 waiver、旧 SHA**。
- 解决后 `git add tools/xmnpu_guard.py && git cherry-pick --continue` 成功（`36685f1`）。

## 验证（worktree 缺 gitignored 夹具：用指向主仓的临时只读 symlink；结束后仅删 symlink，git status 干净）
- `tools/test_xmnpu_p2_tma_probe_p0b.py`：**38/38 PASS**
- `tools/test_xmnpu_p2_tma_probe_w4b_lite.py`：**39/39 PASS**
- `tools/test_xmnpu_guard.py`：**214/214 PASS**（FAIL=0 ERR=0）
- P0-B `--emit/--check --out-dir artifacts/xmnpu/p2gemm_static/ab2b_p0b_cbox2`：严格 PASS，`waived=18`；`--no-waiver` 负例=**18 FAIL**（plan=`610d21f8…`，ELF=`2c789098…` 复用 B8）
- W4b-lite `--emit/--check --out-dir artifacts/xmnpu/p2gemm_static/ab2b_w4b_lite`：严格 PASS，`waived=12`；`--no-waiver` 负例=**12 FAIL**（plan=`258df66f…`，ELF=`9bda4e7d…` 新 K=2）
- runner `--check`（P0-B/W4b-lite，`--art-dir`）：均 PASS（strict+waived 18/12）
- runner `--dry-run`（P0-B/W4b-lite）：仅打印计划窗口/命令，**未触 adb/su/设备**
- `artifacts/xmnpu/qa/run_local_tests.py`：**30/30 PASS**，FAILS=[]，real 38.4s（user 162.6s / sys 7.3s）
- `git diff --check`：通过

## 文档/SDK 同步（本批）
- 根/SDK 镜像同步：`README.md`、`sdk/xmnpu/README.md`（新增 R132 节；R131 hash 补实）、`sdk/xmnpu/CHANGELOG.md`（新增 R132 条目）、`docs/final-report.md`+SDK、`docs/xmnpu-v1.0-release-notes-draft.md`+SDK（补 R132 事实 + Q90 暂缓注记）、`notes/xmnpu-v1-acceptance.md`+SDK、`notes/xmnpu-toolchain-status.md`+SDK（新增 §186 R132）。
- 6 篇新笔记镜像到 `sdk/xmnpu/notes/`（与 root 同名一致）：Q88/Q89/P0-B/P0-B-review/W4b-lite/W4b-lite-review。
- SDK 工具/测试/guard 镜像同步：`xmnpu_p2_tma_probe_p0b.py`、`xmnpu_p2_tma_probe_p0b_run.py`、`test_xmnpu_p2_tma_probe_p0b.py`、`xmnpu_p2_tma_probe_w4b_lite.py`、`xmnpu_p2_tma_probe_w4b_lite_run.py`、`test_xmnpu_p2_tma_probe_w4b_lite.py`、`xmnpu_guard.py`。
- 新增本记录 `notes/xmnpu-p3-sdk-sync-20261229-r132.md`（根+SDK 镜像）。
- 未改：`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`、`.gitignore`、验收判定/阈值/默认行为；未改写 a3bae01/0566b9d 历史评审原文。

## tools/xmnpu_doc_counts.py --json（主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目` 实测，2026-12-29）
```json
{
  "counts": {
    "notes_md": {
      "source": "os.scandir(notes/) 顶层，仅 *.md 文件",
      "value": 532
    },
    "notes_top_level_files": {
      "source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）",
      "value": 535
    },
    "sdk_xmnpu": {
      "disk": {
        "count": 1768,
        "file_bytes": 303195686,
        "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）",
        "status": "ok"
      },
      "du": {
        "du_bytes": 303274420,
        "source": "du -sb /vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）",
        "status": "ok"
      },
      "tracked": {
        "count": 1036,
        "file_bytes": 24782323,
        "source": "git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和",
        "status": "ok"
      }
    },
    "tools_top_level_py": {
      "source": "os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）",
      "value": 357
    }
  },
  "extra_dirs": {},
  "root": "/vol1/1000/DeepSeek 工作区/小米Pad项目",
  "schema_version": 1
}
```

## 边界/残留
- **Q90 未入批**；P0-B/W4b-lite 设备窗暂缓（未批准），不得宣称 PASS/设备验证；离线 plan/工件不作生产/验收。
- 未触设备/未 push/未改验收判定/阈值/guard 语义/CLI/默认行为（本批 guard 变更仅为两套新合同的冲突合并登记）。
- D1–D9 待用户/lead 决策；Q73 runner 入库/`.gitignore` 放行未实施。
- 验收 1/2 PASS，3/4 PARTIAL，M2 未达成；不宣称发布就绪/已归档。
- main 仍为 `b79b873`（本提交后可 `git merge --ff-only ice/batch-r132`）。
