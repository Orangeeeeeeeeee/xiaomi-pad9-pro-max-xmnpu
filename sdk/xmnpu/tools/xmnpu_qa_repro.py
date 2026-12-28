#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""xmnpu 本地 QA 26/26 夹具只读预检工具（主机离线）。

目的：让发布/评审者能快速、只读地检查主仓或干净 worktree 中本地 QA 26/26
所需夹具是否齐备，并打印补齐建议命令（`--print-setup` 只打印、不执行）。

硬约束：
- **只读**：本工具绝不创建/修改/删除任何文件或 symlink；
- **主机离线**：无 adb/su/NPU/设备访问；
- 不替代真实 QA 运行（运行命令与 TMPDIR 约定见 notes/xmnpu-qa-reproducibility.md §4）。

依据（每个检查项的路径与最低要求都有文档/代码引用，见 CHECKS[].source；
计数于 2026-12-28 在主仓 a67c175 实测）：
- QA 入口 `artifacts/xmnpu/qa/run_local_tests.py` 被 `.gitignore:5` 忽略，
  不随仓库分发（notes/xmnpu-qa-reproducibility.md §1–§2）；
- 夹具清单见 Q27 笔记 §3；实测：fsr4 npz=4、models/prepared=23、
  models/golden=27（npz）；
- 本地 QA 26 的硬依赖 = qa_entry / qa_dir / qa_test_scripts / mlvenv / fsr4 npz；
  `tools/npu/out`、`artifacts/xmnpu/kernels`、`artifacts/mac-analysis/kernels`、
  `artifacts/xmnpu/tileir` 在当前代码中仅被真机 push / lowering 路径引用
  （本地 QA 26 不直接读取，见各项 note），`models/prepared|golden` 为模型库
  复现依赖——按 Q27 清单仍检查，scope 标为 broader。
- `artifacts/fsr4_real_capture/r1080`（Q21 记录的首跑缺口）在当前代码中已无
  引用（fsr402_full 改为 1920x1080 compile-only，test_xmnpu_fsr402_full.py:21/212），
  主仓亦不存在该目录，故不作检查项。

用法：
  tools/mlvenv/bin/python tools/xmnpu_qa_repro.py [--check]
      [--root PATH] [--fixtures-root PATH] [--json]
      [--print-setup --target-root PATH]

  --root           仓库根（默认按脚本位置推断：<repo>/tools/ 的上一级）
  --fixtures-root  只读夹具来源（干净 worktree 时指向主仓；仅用于
                   artifacts/models/fsr4-tests/npu-out/mlvenv 类依赖项）
  --json           输出稳定 JSON（schema "xmnpu.qa_repro.v1"）
  --print-setup    仅对 --target-root 打印补齐建议命令（不执行）；
                   必须同时给出 --target-root

退出码：0=全部齐备（含经 fixtures-root 只读回退）；1=有 missing/insufficient/error；
        2=用法错误（root/fixtures-root 不存在、--print-setup 缺 --target-root）。

items[] 字段：id/path/exists/count/expected/status/remediation，另附
scope/source/note/resolved/via_fixtures。exists=在 root 或 fixtures_root 任一处
可用；status: ok | ok_via_fixtures | missing | insufficient | error。
"""
import argparse
import fnmatch
import json
import os
import re
import sys

SCHEMA = "xmnpu.qa_repro.v1"

# run_local_tests.py TESTS 清单（artifacts/xmnpu/qa/run_local_tests.py:26-53，26 项）。
# 这些 tools/test_xmnpu_*.py 为 git 跟踪文件，干净 worktree 中应当存在；
# 若驱动存在，main() 会解析其 TESTS 名单并与本清单比对（漂移时给出警告）。
QA_TEST_SCRIPTS = [
    "conv_graph", "conv_guard", "dense_cvt", "elem", "elem_graph", "exactconv",
    "fp8_decode", "fp8_quant", "fsr402_body", "fsr402_ct2d", "fsr402_exact_ct2d",
    "fsr402_exact_e2e", "fsr402_fast", "fsr402_full", "fsr402_p0", "fsr402_p36",
    "fsr402_scale", "fsr4_fp8", "gather_graph", "onnx_conv", "onnx_gather",
    "onnx_groupconv", "onnx_qconv", "onnx_slice", "phase", "quant_stock",
]

# 检查项定义。kind: file | dir | dir_glob | named_files
# expected: 最低要求计数（file 为 1；dir_glob/named_files 为文档/实测基线）
# from_fixtures: 是否允许经 --fixtures-root 只读回退（任务口径：
#   artifacts/models/fsr4-tests/npu-out/mlvenv 可从 fixtures root 取；
#   git 跟踪的测试脚本必须在目标 root）
CHECKS = [
    {
        "id": "qa_entry",
        "path": "artifacts/xmnpu/qa/run_local_tests.py",
        "kind": "file",
        "expected": 1,
        "scope": "qa26",
        "source": "Q27 §1–§2；.gitignore:5（artifacts/ 被忽略）；主仓实测存在（2026-12-28）",
        "from_fixtures": True,
        "link_path": "artifacts/xmnpu/qa",  # 建议链接整个 qa 目录（覆盖入口与可写目录）
        "remediation": "从主仓只读 symlink/copy artifacts/xmnpu/qa（见 --print-setup）",
        "note": "QA 26 入口；被 .gitignore 忽略，干净 checkout 不存在",
    },
    {
        "id": "qa_dir",
        "path": "artifacts/xmnpu/qa",
        "kind": "dir",
        "min_count": 1,
        "expected": None,
        "scope": "qa26",
        "source": "run_local_tests.py:20-23（QA/LOGS 路径）、:89-91（results.json 写入）",
        "from_fixtures": True,
        "link_path": "artifacts/xmnpu/qa",  # 与 qa_entry 同一链接，建议去重
        "remediation": "目录须存在且可写（QA 运行写入 logs/ 与 results.json）",
        "note": "logs/ 与 results.json 为运行期输出（驱动自动创建 logs/），非前置夹具",
    },
    {
        "id": "qa_test_scripts",
        "path": "tools/test_xmnpu_*.py（26 项，名单见 QA_TEST_SCRIPTS）",
        "kind": "named_files",
        "files": ["tools/test_xmnpu_%s.py" % n for n in QA_TEST_SCRIPTS],
        "expected": 26,
        "scope": "qa26",
        "source": "run_local_tests.py:26-53 TESTS 清单；git 跟踪文件",
        "from_fixtures": False,  # 仓库内容，必须在目标 root
        "remediation": "git 跟踪文件；若缺失应检查 worktree 完整性（git checkout -- tools/）",
        "note": "干净 checkout 应自带；缺失说明 worktree 异常而非夹具缺口",
    },
    {
        "id": "mlvenv_python",
        "path": "tools/mlvenv/bin/python",
        "kind": "file",
        "executable": True,
        "expected": 1,
        "scope": "qa26",
        "source": "AGENTS.md §3（统一解释器）；run_local_tests.py:18（PY 路径）",
        "from_fixtures": True,
        "link_path": "tools/mlvenv",  # 二进制环境：整体 symlink，不建单文件
        "remediation": "从主仓整体只读 symlink tools/mlvenv（二进制环境，不可由仓库重建）",
        "note": "二进制环境（python3 symlink）；--print-setup 建议链接整个 tools/mlvenv",
    },
    {
        "id": "fsr4_tests_npz",
        "path": "tools/fsr4/tests",
        "kind": "dir_glob",
        "glob": "*.npz",
        "expected": 4,
        "scope": "qa26",
        "source": "Q27 §3（4 个）；.gitignore:40；实测 4（2026-12-28）；"
                  "exactconv:537/539 点名 fsr4_ref_64x40_seed0.npz / fsr4_ref_320x240_seed7.npz；"
                  "9 个 QA 测试引用该目录",
        "from_fixtures": True,
        "remediation": "从主仓只读 symlink tools/fsr4/tests",
        "note": "代码点名的最低集为 2 个 fsr4_ref_*.npz（exactconv 默认用 64x40，"
                "--full 加 320x240）；期望 4 为 Q27/实测基线（另 2 个 wgsl npz 当前代码未引用）",
    },
    {
        "id": "npu_out",
        "path": "tools/npu/out",
        "kind": "dir",
        "min_count": 1,
        "expected": None,
        "scope": "broader",
        "source": "Q27 §3（runner 构建产物，R109 §3）；.gitignore:33；"
                  "conv_graph:20/186、dense_cvt:35/384、elem:42/484、elem_graph:39/478、"
                  "onnx_conv:22/231、onnx_gather:26/229、gather_graph:19/135、phase:34/276",
        "from_fixtures": True,
        "remediation": "从主仓只读 symlink tools/npu/out",
        "note": "xmnpu_kgraph_run 仅被真机 push 路径引用（本地 QA 26 不执行 runner）；"
                "真机冒烟/设备验证需要",
    },
    {
        "id": "xmnpu_kernels",
        "path": "artifacts/xmnpu/kernels",
        "kind": "dir",
        "min_count": 1,
        "expected": None,
        "scope": "broader",
        "source": "Q27 §3（R110 §5）；实测 25 个文件（2026-12-28）；"
                  "exactconv:258/272、onnx_slice:22/147、elem_graph:482（均为真机 push）",
        "from_fixtures": True,
        "remediation": "从主仓只读 symlink artifacts/xmnpu/kernels",
        "note": "ELF 仅真机 push 路径引用；本地 QA 26 不直接读取",
    },
    {
        "id": "mac_analysis_kernels",
        "path": "artifacts/mac-analysis/kernels",
        "kind": "dir",
        "min_count": 1,
        "expected": None,
        "scope": "broader",
        "source": "Q27 §3；gather_graph:20/136、onnx_gather:27/230（elf30_gatherFloat.elf，真机 push）",
        "from_fixtures": True,
        "remediation": "从主仓只读 symlink artifacts/mac-analysis/kernels",
        "note": "elf30_gatherFloat.elf 仅真机 push 路径引用；本地 QA 26 不直接读取",
    },
    {
        "id": "tileir",
        "path": "artifacts/xmnpu/tileir",
        "kind": "dir",
        "min_count": 1,
        "expected": None,
        "scope": "broader",
        "source": "Q27 §3（R110 §5 lowering/bundle 夹具）；实测 35 个文件（2026-12-28）；"
                  "QA 26 测试未引用（grep 验证）",
        "from_fixtures": True,
        "remediation": "从主仓只读 symlink artifacts/xmnpu/tileir",
        "note": "lowering/bundle 夹具；本地 QA 26 不直接读取",
    },
    {
        "id": "models_prepared",
        "path": "models/prepared",
        "kind": "dir_glob",
        "glob": "*.onnx",
        "expected": 23,
        "scope": "broader",
        "source": "Q27 §3（23 项）；models/.gitignore（prepared/）；models.json 23 模型清单；"
                  "实测 23（2026-12-28）；e2e_registry:97、bench:24、ir:2604+",
        "from_fixtures": True,
        "remediation": "从主仓只读 symlink models/prepared，或经 models/download_models.py（已跟踪）获取",
        "note": "模型库复现依赖（e2e/registry/IR）；本地 QA 26 不直接读取",
    },
    {
        "id": "models_golden",
        "path": "models/golden",
        "kind": "dir_glob",
        "glob": "*.npz",
        "expected": 27,
        "scope": "broader",
        "source": "Q27 §3（27 个）；models/.gitignore（golden/*）；实测 27 npz（2026-12-28）；"
                  "lowering:35、int8_graph_compile:75",
        "from_fixtures": True,
        "remediation": "从主仓只读 symlink models/golden（golden 为本地生成，无获取脚本）",
        "note": "对比 golden；模型库复现依赖；本地 QA 26 不直接读取",
    },
]

ITEM_BY_ID = {c["id"]: c for c in CHECKS}


def driver_test_names(path):
    """解析 QA 驱动的 TESTS 名单；驱动不存在/不可读时返回 None。"""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return None
    names = re.findall(r'\("([A-Za-z0-9_]+)",\s*\[', text)
    return names or None


def _count_entries(base):
    """目录条目计数；不可读时抛出 OSError（由调用方捕获记为 error）。"""
    return sum(1 for _ in os.scandir(base))


def _evaluate(base, item):
    """在 base 下评估一项。返回 dict：
    exists(bool), count(int|None), ok(bool), error(str|None)。
    只读：仅 stat/scandir/listdir。"""
    p = os.path.join(base, item["path"])
    kind = item["kind"]
    try:
        if kind == "file":
            exists = os.path.isfile(p)
            count = 1 if exists else 0
            ok = exists
            if exists and item.get("executable"):
                ok = os.access(p, os.X_OK)
            return {"exists": exists, "count": count, "ok": ok, "error": None,
                    "resolved": p if exists else None}
        if kind == "dir":
            exists = os.path.isdir(p)
            if not exists:
                return {"exists": False, "count": 0, "ok": False, "error": None,
                        "resolved": None}
            count = _count_entries(p)
            min_count = item.get("min_count", 1)
            return {"exists": True, "count": count, "ok": count >= min_count,
                    "error": None, "resolved": p}
        if kind == "dir_glob":
            exists = os.path.isdir(p)
            if not exists:
                return {"exists": False, "count": 0, "ok": False, "error": None,
                        "resolved": None}
            names = os.listdir(p)
            count = sum(1 for n in names if fnmatch.fnmatch(n, item["glob"]))
            expected = item.get("expected", 1)
            return {"exists": True, "count": count, "ok": count >= expected,
                    "error": None, "resolved": p}
        if kind == "named_files":
            files = item["files"]
            count = 0
            for rel in files:
                try:
                    if os.path.isfile(os.path.join(base, rel)):
                        count += 1
                except OSError:
                    pass
            expected = item.get("expected", len(files))
            return {"exists": count > 0, "count": count, "ok": count >= expected,
                    "error": None, "resolved": None}
        raise ValueError("unknown kind %r" % kind)
    except OSError as e:
        return {"exists": False, "count": None, "ok": False,
                "error": "%s: %s" % (type(e).__name__, e), "resolved": None}


def _status_from(ev, item):
    """由评估结果推 status（不含 fixtures 回退）。"""
    if ev["error"]:
        return "error"
    if ev["ok"]:
        return "ok"
    if ev["count"] and ev["count"] > 0:
        return "insufficient"
    return "missing"


def check_item(root, fixtures_root, item):
    """检查单项：先 root，缺失/不足时按 from_fixtures 允许经 fixtures_root 回退。"""
    res = {
        "id": item["id"],
        "path": item["path"],
        "exists": False,
        "count": None,
        "expected": item.get("expected"),
        "status": "missing",
        "scope": item["scope"],
        "source": item["source"],
        "remediation": item["remediation"],
        "note": item.get("note", ""),
        "resolved": None,
        "via_fixtures": False,
    }
    ev = _evaluate(root, item)
    res["count"] = ev["count"]
    res["status"] = _status_from(ev, item)
    if ev["ok"]:
        res["exists"] = True
        res["resolved"] = ev["resolved"]
        return res
    # fixtures-root 只读回退
    if fixtures_root and item.get("from_fixtures"):
        fev = _evaluate(fixtures_root, item)
        if fev["ok"]:
            res["exists"] = True
            res["count"] = fev["count"]
            res["status"] = "ok_via_fixtures"
            res["resolved"] = fev["resolved"]
            res["via_fixtures"] = True
            res["note"] = (res["note"] + "；" if res["note"] else "") + \
                "本 root 缺失，经 fixtures_root 只读可用（实际运行需 symlink/复制进 worktree）"
        elif fev["error"] and not ev["error"]:
            # root 本身缺失/不足，fixtures 又不可读：保留 root 侧结论，附加 fixtures 错误
            if ev["count"] in (None, 0):
                res["status"] = "error"
                res["note"] = (res["note"] + "；" if res["note"] else "") + \
                    "fixtures_root 读取异常：%s" % fev["error"]
    return res


def run_checks(root, fixtures_root):
    results = [check_item(root, fixtures_root, item) for item in CHECKS]
    # 驱动名单漂移警告（仅当 QA 入口存在时可解析）
    entry = os.path.join(root, "artifacts/xmnpu/qa/run_local_tests.py")
    names = driver_test_names(entry)
    if names is not None and names != QA_TEST_SCRIPTS:
        for r in results:
            if r["id"] == "qa_test_scripts":
                r["note"] = (r["note"] + "；" if r["note"] else "") + \
                    "警告：驱动 TESTS 名单与本工具内置清单不一致（驱动 %d 项 vs 内置 %d 项），" \
                    "请更新 QA_TEST_SCRIPTS" % (len(names), len(QA_TEST_SCRIPTS))
    missing = [r["id"] for r in results if r["status"] not in ("ok", "ok_via_fixtures")]
    return results, missing


def _fmt_count(r):
    if r["count"] is None:
        return "-"
    if r["expected"] is None:
        return "n=%d" % r["count"]
    return "n=%d/%d" % (r["count"], r["expected"])


STATUS_LABEL = {
    "ok": "OK",
    "ok_via_fixtures": "VIA-FIX",
    "missing": "MISSING",
    "insufficient": "INSUFF",
    "error": "ERROR",
}


def print_human(results, missing, root, fixtures_root):
    print("xmnpu QA 夹具只读预检（schema %s；本工具不创建/修改任何文件）" % SCHEMA)
    print("root: %s" % root)
    print("fixtures_root: %s" % (fixtures_root or "（未指定）"))
    print("")
    for r in results:
        label = STATUS_LABEL[r["status"]]
        print("[%s] %-22s %s  (%s)" % (label, r["id"], r["path"], _fmt_count(r)))
        if r["status"] == "ok_via_fixtures":
            print("        经 fixtures_root 只读可用：%s" % r["resolved"])
        if r["status"] in ("missing", "insufficient", "error"):
            print("        建议：%s" % r["remediation"])
    print("")
    n_ok = sum(1 for r in results if r["status"] in ("ok", "ok_via_fixtures"))
    print("摘要：%d 项检查，%d 齐备，%d 缺失/不足/错误%s" % (
        len(results), n_ok, len(missing),
        "" if not missing else "：" + ", ".join(missing)))
    print("注意：本检查不替代真实 QA 运行；运行命令见 notes/xmnpu-qa-reproducibility.md §4。")


def setup_suggestions(target, fixtures_root, results):
    """为 target 中缺失/不足的项生成建议命令（仅返回文本，绝不执行）。"""
    lines = []
    suggested_links = set()
    for r in results:
        if r["status"] in ("ok", "ok_via_fixtures"):
            continue
        item = ITEM_BY_ID[r["id"]]
        if not item.get("from_fixtures"):
            lines.append("# %s: %s 为 git 跟踪内容，缺失时应检查 worktree 完整性"
                         "（如 git checkout -- tools/），不应以 symlink 补齐" % (r["id"], item["path"]))
            continue
        if not fixtures_root:
            lines.append("# %s: 缺失；需 --fixtures-root 指向主仓才能给出具体补齐命令" % r["id"])
            continue
        fev = _evaluate(fixtures_root, item)
        if not fev["ok"]:
            lines.append("# %s: 目标缺失且 fixtures 来源亦不可用（%s）；需先获取/重新生成后再链接"
                         % (r["id"], item["remediation"]))
            continue
        fpath = os.path.join(fixtures_root, item["path"])
        link_rel = item.get("link_path", item["path"])
        tlink = os.path.join(target, link_rel)
        if r["status"] in ("missing", "error"):
            if link_rel in suggested_links:
                continue
            suggested_links.add(link_rel)
            lines.append('mkdir -p "%s"' % os.path.dirname(tlink))
            lines.append('ln -s "%s" "%s"' % (fpath, tlink))
            lines.append('# 用后清理（仅删 symlink，绝不 rm -rf 主仓路径）：rm "%s"' % tlink)
        elif r["status"] == "insufficient":
            tdir = os.path.join(target, item["path"])
            lines.append('# %s: 目录存在但计数不足（%s/%s）；可无覆盖合并复制（-n）：'
                         % (r["id"], r["count"], r["expected"]))
            lines.append('cp -an "%s/." "%s/"' % (fpath, tdir))
    if not lines:
        lines.append("# 目标 root 夹具齐备，无需补齐。")
    return lines


def print_setup(target, fixtures_root, results, missing):
    print("xmnpu QA 夹具补齐建议（仅打印命令，本工具不执行、不创建/修改任何文件）")
    print("target_root: %s" % target)
    print("fixtures_root: %s" % (fixtures_root or "（未指定）"))
    print("")
    for line in setup_suggestions(target, fixtures_root, results):
        print(line)
    print("")
    print("# 安全提示：")
    print("# 1. 优先只读 symlink 到主仓夹具；QA 运行后务必清理 symlink（上面逐条给出 rm 命令）。")
    print("# 2. symlink artifacts/xmnpu/qa 后，QA 运行会经 symlink 把 logs/results.json 写入主仓"
          " artifacts 目录（R109/R110 先例：跑后清理）；如不希望写主仓，可改为 cp -a 复制该目录。")
    print("# 3. TMPDIR 须在 /vol1 下（R109/R110 先例）：export TMPDIR=\"%s\""
          % os.path.join(target, ".worktrees", "_tmp"))
    print("# 4. 不修改 .gitignore、不提交夹具/symlink；运行后用 git status --short 确认无新增跟踪。")
    print("# 5. tools/mlvenv 为二进制环境：整体 symlink，不要创建单个文件。")
    print("# 6. models/prepared 亦可经 models/download_models.py（已跟踪）获取；golden 为本地生成，无获取脚本。")
    print("# 7. 本检查/建议不替代真实 QA 运行；运行命令见 notes/xmnpu-qa-reproducibility.md §4。")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="xmnpu 本地 QA 26/26 夹具只读预检（不创建/修改任何文件；不触设备）")
    ap.add_argument("--check", action="store_true",
                    help="显式检查模式（默认行为；有缺失时退出码 1）")
    ap.add_argument("--root", default=None,
                    help="仓库根（默认按脚本位置推断）")
    ap.add_argument("--fixtures-root", default=None,
                    help="只读夹具来源（干净 worktree 时指向主仓）")
    ap.add_argument("--json", action="store_true", help="输出稳定 JSON")
    ap.add_argument("--print-setup", action="store_true",
                    help="仅对 --target-root 打印补齐建议命令（不执行）")
    ap.add_argument("--target-root", default=None,
                    help="--print-setup 的目标 worktree 根")
    a = ap.parse_args(argv)

    root = a.root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        sys.stderr.write("错误：--root 不是目录：%s\n" % root)
        return 2
    fixtures_root = None
    if a.fixtures_root:
        fixtures_root = os.path.abspath(a.fixtures_root)
        if not os.path.isdir(fixtures_root):
            sys.stderr.write("错误：--fixtures-root 不是目录：%s\n" % fixtures_root)
            return 2

    if a.print_setup:
        if not a.target_root:
            sys.stderr.write("错误：--print-setup 需要 --target-root 指定要补齐的 worktree\n")
            return 2
        target = os.path.abspath(a.target_root)
        if not os.path.isdir(target):
            sys.stderr.write("错误：--target-root 不是目录：%s\n" % target)
            return 2
        # print-setup 的 status 以 target_root 自身为准（不做 fixtures 回退）：
        # 目的是列出该 worktree 缺什么、如何从 fixtures 来源补齐。
        results, missing = run_checks(target, None)
        if a.json:
            print(json.dumps({
                "schema": SCHEMA,
                "ok": not missing,
                "root": target,
                "fixtures_root": fixtures_root,
                "mode": "print-setup",
                "items": results,
                "missing": missing,
            }, indent=1, ensure_ascii=False))
        else:
            print_setup(target, fixtures_root, results, missing)
        return 0 if not missing else 1

    results, missing = run_checks(root, fixtures_root)
    if a.json:
        print(json.dumps({
            "schema": SCHEMA,
            "ok": not missing,
            "root": root,
            "fixtures_root": fixtures_root,
            "items": results,
            "missing": missing,
        }, indent=1, ensure_ascii=False))
    else:
        print_human(results, missing, root, fixtures_root)
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())