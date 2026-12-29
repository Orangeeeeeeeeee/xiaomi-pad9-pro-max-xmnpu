# P3 SDK/文档同步记录（2026-12-29 R129）

- 分支：`ice/batch-r129`（worktree `.worktrees/ice_batch_r129`）
- 基线：main `434805e`（R128）
- 范围：集成 P2-1（`f37a0d0`）+ Q74（`17cc6dd`）+ beam 评审（`711043d`）+ Q75（`078f186`）；文档/SDK/计数同步。**仅主机/离线集成，不 push / 本轮未触设备。**

## 1. Cherry-pick 映射（按序，无冲突）

| 序号 | 源提交 | 源分支/基线 | worktree 提交 | 说明 |
|---:|---|---|---|---|
| 1 | `f37a0d0` | `ice/fix-f32-lower-graph` @ `6a118e5` | `71cf162` | P2-1：`tools/xmnpu_lowering.py` `_lower_gemm` 对 `precision='f32'` 非量化 MatMul/Gemm fail-closed（E_DTYPE），与 `compile_model/CLI` 同口径；新增 `tools/test_xmnpu_lower_graph_f32_failclosed.py`（6 项）+ `notes/xmnpu-p2-gemm-lower-graph-f32-fail-closed.md` |
| 2 | `17cc6dd` | `qwen/p2-gemm-precision-memo-review` @ `434805e` 基线上下文 | `4858e3d` | Q74：独立复核 Q70 Route A 精度/CLI 契约备忘（`notes/xmnpu-p2-gemm-route-a-precision-memo-review.md`） |
| 3 | `711043d` | `beam/p2-f32-failclosed-review` @ `f37a0d0` | `b3637b9` | beam 评审：P2-1 fail-closed 独立代码/测试评审 PASS（`notes/xmnpu-p2-gemm-lower-graph-f32-failclosed-review.md`） |
| 4 | `078f186` | `qwen/v1-perf-evidence-final-audit` @ `434805e` | `1245fef` | Q75：验收 3“同精度设备性能 A/B”证据最终审计（`notes/xmnpu-v1-perf-evidence-final-audit.md`） |

## 2. 事实/边界（必须保持）

- **P2-1（f37a0d0/71cf162）**：仅使直接 API `lower_graph(precision='f32')` 对非量化 MatMul/Gemm fail-closed（E_DTYPE），与 `compile_model/CLI` f32 不可用口径一致；**不新增 f32 计算路径**；既有 f16/量化/conv/Route A/AB2b 路径不变；quant f32 路由（`needs_int8_lowering` / int8 lowering 路径）不变（测试覆盖）。
- **Q74（17cc6dd/4858e3d）**：独立复核 Q70，P1-1/P1-2/P2-1 实测复现核对通过；无 P0/P1；P2-1 已由本批 f37a0d0 收口（fail-closed），但 P1-1/P1-2 仍待用户/lead 裁决（本批不改 AGENTS/CLI 默认/验收口径）。
- **beam 评审（711043d/b3637b9）**：PASS；无 P0/P1；确认 P2-1 仅 fail-closed、不改合同/数值路径/quant 路由。
- **Q75（078f186/1245fef）**：验收 3 仍为 **PARTIAL（不得写 PASS）**；无同精度设备 A/B / 无手写同图基线 / 无 ORT GPU-xnnl 对比；M2 不能由此项单独关闭；不构成 Gate M2/M3/验收 3 达成。
- **仍待用户/lead 决策（本批不改）**：P1-1（auto/f32 需显式 `--precision f16` 的产品口径）、P1-2（AGENTS 旧 ULP 措辞与 roadmap §0 Path C 不一致）；Q73 QA runner 纳入 git/`xmnpu_qa_repro.py` 26→30 同步；Q78 决策；Q76-Q80 审计留待 R130。不得并入 Q76–Q80/Q78 决策（R130 处理）。
- **边界**：不改 `AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`（+SDK 镜像）、`.gitignore`、CLI 默认、guard/阈值/合同/waiver/验收判定；不触设备/adb/su/NPU/重启；不 push；不改历史事实。

## 3. 验证（主机/离线）

worktree 缺失 gitignored 夹具（`tools/mlvenv`、`artifacts`、`models/prepared`、`models/golden`、`tools/fsr4/tests`、`tools/npu/out`）时使用指向主仓的**临时只读 symlink**，结束后清理并 `git restore` 误删的 tracked `tools/fsr4`/`tools/npu` 文件，worktree 恢复干净。

- `tools/mlvenv/bin/python tools/test_xmnpu_lower_graph_f32_failclosed.py`：**6/6 PASS**
- `tools/mlvenv/bin/python tools/test_xmnpu_gemm_chunking.py`：**67/67 PASS**
- `tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_rank2_m.py`：**24/24 PASS**
- `tools/mlvenv/bin/python tools/test_xmnpu_guard.py`：**214/214 PASS**（32.698s）
- `tools/mlvenv/bin/python tools/test_xmnpu_p3_compat.py`：**6/6 PASS**（66.956s；需 prepared/golden 夹具 symlink）
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py`：**30/30 PASS**（37.7s，FAILS: []；首跑因 worktree 缺 fsr4 测试夹具/runner 环境问题失败项，补齐只读 symlink 后重跑全绿）
- `git diff --check`：通过

可选轻量核验（主机/离线，不触设备）：`lower_graph(precision='f32')` 对非量化 MatMul/Gemm 抛 E_DTYPE；f16 MatMul 正常 lowering（nodes>0）。与新增单测/既有 guard 测试一致。

## 4. 文档/SDK 同步

- 根+SDK：`README.md` / `sdk/xmnpu/README.md` 增补 R129 近期更新；`sdk/xmnpu/CHANGELOG.md` 增补 R129；`docs/final-report.md` + `sdk/xmnpu/docs/final-report.md` 增补 R129 事实补注；`docs/xmnpu-v1.0-release-notes-draft.md` + `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md` 增补 R129 fact update（`cmp` 验证一致）；`notes/xmnpu-toolchain-status.md` + `sdk/xmnpu/notes/xmnpu-toolchain-status.md` 新增 §183；本记录 `notes/xmnpu-p3-sdk-sync-20261229-r129.md` + SDK 镜像。
- SDK 镜像新笔记（与根一致）：`xmnpu-p2-gemm-lower-graph-f32-fail-closed.md`、`xmnpu-p2-gemm-route-a-precision-memo-review.md`、`xmnpu-p2-gemm-lower-graph-f32-failclosed-review.md`、`xmnpu-v1-perf-evidence-final-audit.md`。
- SDK 镜像工具/测试（与根一致）：`sdk/xmnpu/tools/xmnpu_lowering.py`、`sdk/xmnpu/tools/test_xmnpu_lower_graph_f32_failclosed.py`。
- 计数同步：仅本节记录实测计数；不改 AGENTS/roadmap/历史计数表述。

## 5. 待决项/未改（按指令）

- **未改（待决）**：`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`（+SDK 镜像）、`.gitignore`、`tools/xmnpu_qa_repro.py`（+SDK 镜像）、CLI 默认、guard/阈值/合同/waiver/验收判定。
- **未并入（R130）**：Q76–Q80/Q78 决策；Q73 runner 版本化/计数 26→30 治理落地仍待裁决。
- **P1-1/P1-2 仍待决**：auto/f32 MatMul 产品口径、AGENTS ULP 旧措辞 vs roadmap §0 Path C；本批不改。
- **Q75 结论**：验收 3 仍 PARTIAL（无同精度设备 A/B / 手写同图基线 / ORT GPU-xnnl）；不得写 Gate M2/M3/验收 3 达成。

## 6. 最终提交 / ff

- 最终 docs/SDK 同步提交：见 git log（本记录随该提交入库）。
- ff-only：确认主仓 main 仍 `434805e` 后执行 `git -C /vol1/1000/DeepSeek\ 工作区/小米Pad项目 merge --ff-only ice/batch-r129`。

## 7. 计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）

```json
{
  "counts": {
    "notes_md": {
      "source": "os.scandir(notes/) 顶层，仅 *.md 文件",
      "value": 519
    },
    "notes_top_level_files": {
      "source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）",
      "value": 522
    },
    "sdk_xmnpu": {
      "disk": {
        "count": 1023,
        "file_bytes": 24664943,
        "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）",
        "status": "ok"
      },
      "du": {
        "du_bytes": 24717671,
        "source": "du -sb /vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r129/sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）",
        "status": "ok"
      },
      "tracked": {
        "count": 1017,
        "file_bytes": 24634408,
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
  "root": "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r129",
  "schema_version": 1
}
```
