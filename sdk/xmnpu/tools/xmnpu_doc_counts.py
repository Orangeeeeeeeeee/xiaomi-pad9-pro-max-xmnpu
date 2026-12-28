#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""xmnpu_doc_counts.py — 只读的项目计数校验工具（任务 Q8）。

用途
    为文档/报告里反复出错的计数与字节口径提供一个稳定、可复现的核对来源。
    本工具严格只读：绝不修改、创建或删除任何文件（仅调用只读的 git/du 子进程，
    且先做可用性探测）。

统计口径（每个字段在 JSON 中都带 source 标注）
    tools_top_level_py    root/tools 顶层 *.py 文件数（非递归；含指向文件的符号链接，不含目录）
    notes_md              root/notes 顶层 *.md 文件数（非递归）
    notes_top_level_files root/notes 顶层全部文件数（任意扩展名，非递归，不含子目录）
    sdk_xmnpu.tracked     sdk/xmnpu 中 git 跟踪的文件数与 file_bytes（st_size 之和）；
                          用 `git ls-files -z` + os.stat。无 git / 不在 git 仓库 → 标记
                          unavailable（不猜测）；git 命令真实失败 → 结构化错误（退出码 2）。
    sdk_xmnpu.disk        sdk/xmnpu 磁盘全部文件数与 file_bytes（os.walk 递归，全部文件、
                          不含目录；st_size 之和，符号链接解析到目标大小）。
    sdk_xmnpu.du          du_bytes（`du -sb`，表观字节，含目录 inode 大小，故通常 > file_bytes）。
                          du 字段名固定为 du_bytes，不复用 file_bytes。

退出码
    0 = 正常（或 --expected 一致）
    1 = --expected 不一致
    2 = 错误（缺目录、git 失败、无效 expected、非法参数等）

用法
    tools/mlvenv/bin/python tools/xmnpu_doc_counts.py [--json] [--root PATH]
        [--extra-dir NAME=PATH]... [--expected FILE]

    --json                输出稳定 JSON（键排序、无时间戳）。
    --root PATH           项目根目录（默认：本脚本所在 tools/ 的上一级目录）。
    --extra-dir NAME=PATH 额外统计一个目录（可重复）；同样给出 tracked/disk/du 口径。
    --expected FILE       加载期望 JSON 逐项比对：一致退出 0，不一致退出 1 并打印差异。
                          期望文件可为完整输出（含 counts）或仅 counts 子集；root 字段忽略。

只读保证
    仅使用 os.scandir / os.walk / os.stat 与只读子进程（git ls-files、du -sb）；
    不写任何输入/输出文件，不刷新 git 索引，不创建 __pycache__（仅标准库导入）。
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

SCHEMA_VERSION = 1

EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_ERROR = 2


class DocCountError(Exception):
    """结构化错误：kind + message（+ 可选 detail）。"""

    def __init__(self, kind, message, detail=None):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.detail = detail


# ---------------------------------------------------------------------------
# 基础计数（纯只读）
# ---------------------------------------------------------------------------

def count_top_level(dirpath, ext=None):
    """统计 dirpath 顶层文件数（非递归）。

    ext 给定时仅统计名字以 ext 结尾的文件（如 ".py" / ".md"，大小写敏感，
    与 shell glob *.py 行为一致）。指向文件的符号链接计入；指向目录的符号链接
    与损坏符号链接不计入。
    """
    n = 0
    with os.scandir(dirpath) as it:
        for entry in it:
            try:
                if not entry.is_file():  # 默认跟随符号链接
                    continue
            except OSError:
                continue
            if ext is None or entry.name.endswith(ext):
                n += 1
    return n


def walk_disk(path):
    """os.walk 递归统计 path 下全部文件（不含目录）。

    返回 (count, file_bytes)。file_bytes 为各文件 st_size 之和（符号链接解析到
    目标大小）；无法 stat 的文件（如损坏符号链接）跳过。不跟随符号链接目录
    （os.walk 默认 followlinks=False），避免环路与越界。
    """
    count = 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for name in filenames:
            fp = os.path.join(dirpath, name)
            try:
                st = os.stat(fp)
            except OSError:
                continue
            count += 1
            total += st.st_size
    return count, total


# ---------------------------------------------------------------------------
# git / du 口径（只读子进程，先探测可用性）
# ---------------------------------------------------------------------------

def _which(name):
    return shutil.which(name)


def _run_git(cwd, args):
    """运行 `git -C cwd args`，返回 (returncode, stdout_bytes, stderr_text)。"""
    proc = subprocess.run(
        ["git", "-C", cwd] + list(args),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc.returncode, proc.stdout, proc.stderr.decode("utf-8", "replace")


def git_repo_root(root):
    """返回 root 所在 git 仓库的顶层目录；无 git 或不在仓库内返回 None。"""
    if _which("git") is None:
        return None
    rc, out, _err = _run_git(root, ["rev-parse", "--show-toplevel"])
    if rc != 0:
        return None
    top = os.fsdecode(out).strip()
    return top or None


def tracked_counts(cwd, pathspec, strict=True):
    """统计 cwd 下 pathspec（相对 cwd）的 git 跟踪文件数与 file_bytes。

    用 `git ls-files -z -- pathspec`（仅索引中跟踪的文件）+ os.stat st_size 求和。
    返回 {"status": "ok", "count", "file_bytes", "source"[, "stat_failed"]}。
    strict=True 时 git 命令失败抛 DocCountError("git_failure")；否则返回 unavailable。
    """
    source = ("git ls-files -z -- %s（仅 git 跟踪文件）+ os.stat st_size 求和" % pathspec)
    if _which("git") is None:
        return {"status": "unavailable", "reason": "未找到 git 可执行文件", "source": source}
    rc, out, err = _run_git(cwd, ["ls-files", "-z", "--", pathspec])
    if rc != 0:
        if strict:
            raise DocCountError(
                "git_failure",
                "git ls-files 失败（rc=%d）：%s" % (rc, err.strip()),
                {"cwd": cwd, "pathspec": pathspec})
        return {"status": "unavailable",
                "reason": "git ls-files 失败：%s" % err.strip(),
                "source": source}
    paths = [os.fsdecode(p) for p in out.split(b"\0") if p]
    total = 0
    stat_failed = []
    for p in paths:
        try:
            total += os.stat(os.path.join(cwd, p)).st_size
        except OSError:
            stat_failed.append(p)
    result = {"status": "ok", "count": len(paths), "file_bytes": total, "source": source}
    if stat_failed:
        result["stat_failed"] = stat_failed
    return result


def du_bytes(target):
    """`du -sb target` → du_bytes（表观字节，含目录 inode 大小）。

    返回 {"status": "ok", "du_bytes", "source"} 或 {"status": "unavailable", ...}。
    du 不可用或命令失败均标记 unavailable（不猜测），不抛错。
    """
    source = "du -sb %s（表观字节，含目录 inode 大小，故通常 > file_bytes）" % target
    if _which("du") is None:
        return {"status": "unavailable", "reason": "未找到 du 可执行文件", "source": source}
    proc = subprocess.run(["du", "-sb", target], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        return {"status": "unavailable",
                "reason": "du 失败（rc=%d）：%s" % (proc.returncode,
                                                   proc.stderr.decode("utf-8", "replace").strip()),
                "source": source}
    try:
        value = int(proc.stdout.split()[0])
    except (ValueError, IndexError):
        return {"status": "unavailable", "reason": "无法解析 du 输出", "source": source}
    return {"status": "ok", "du_bytes": value, "source": source}


# ---------------------------------------------------------------------------
# 汇总（API 入口，纯只读）
# ---------------------------------------------------------------------------

def collect_counts(root, extra_dirs=None):
    """采集项目计数。纯只读，返回可 JSON 序列化的结果 dict。

    root：项目根目录（须含 tools/、notes/、sdk/xmnpu/）。
    extra_dirs：{NAME: PATH} 额外目录（同样给 tracked/disk/du 口径）。
    缺目录抛 DocCountError("missing_directory")；sdk/xmnpu 的 git 真实失败抛
    DocCountError("git_failure")。
    """
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise DocCountError("missing_directory", "根目录不存在：%s" % root)

    tools_dir = os.path.join(root, "tools")
    notes_dir = os.path.join(root, "notes")
    sdk_dir = os.path.join(root, "sdk", "xmnpu")
    for d in (tools_dir, notes_dir, sdk_dir):
        if not os.path.isdir(d):
            raise DocCountError("missing_directory", "必需目录不存在：%s" % d)

    sdk_rel = os.path.join("sdk", "xmnpu")

    # sdk/xmnpu tracked：无 git / 不在仓库 → unavailable；真实失败 → 错误
    if git_repo_root(root) is None:
        tracked = {"status": "unavailable",
                   "reason": "无 git 可执行文件或不在 git 仓库内",
                   "source": "git ls-files -z -- %s（仅 git 跟踪文件）+ os.stat st_size 求和" % sdk_rel}
    else:
        tracked = tracked_counts(root, sdk_rel, strict=True)

    disk_count, disk_bytes = walk_disk(sdk_dir)

    counts = {
        "tools_top_level_py": {
            "value": count_top_level(tools_dir, ext=".py"),
            "source": "os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）",
        },
        "notes_md": {
            "value": count_top_level(notes_dir, ext=".md"),
            "source": "os.scandir(notes/) 顶层，仅 *.md 文件",
        },
        "notes_top_level_files": {
            "value": count_top_level(notes_dir),
            "source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）",
        },
        "sdk_xmnpu": {
            "tracked": tracked,
            "disk": {
                "status": "ok",
                "count": disk_count,
                "file_bytes": disk_bytes,
                "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）",
            },
            "du": du_bytes(sdk_dir),
        },
    }

    result = {
        "schema_version": SCHEMA_VERSION,
        "root": root,
        "counts": counts,
        "extra_dirs": {},
    }

    for name in sorted(extra_dirs or {}):
        path = os.path.abspath(extra_dirs[name])
        if not os.path.isdir(path):
            raise DocCountError("missing_directory", "--extra-dir 目录不存在：%s" % path)
        top = git_repo_root(root)
        if top is None:
            tracked_x = {"status": "unavailable",
                         "reason": "无 git 可执行文件或不在 git 仓库内",
                         "source": "git ls-files -z（仅 git 跟踪文件）+ os.stat st_size 求和"}
        else:
            try:
                inside = os.path.commonpath([top, path]) == top
            except ValueError:
                inside = False
            if inside:
                tracked_x = tracked_counts(top, os.path.relpath(path, top), strict=False)
            else:
                tracked_x = {"status": "unavailable",
                             "reason": "目录不在当前 git 仓库内",
                             "source": "git ls-files -z（仅 git 跟踪文件）+ os.stat st_size 求和"}
        x_count, x_bytes = walk_disk(path)
        result["extra_dirs"][name] = {
            "path": path,
            "tracked": tracked_x,
            "disk": {
                "status": "ok",
                "count": x_count,
                "file_bytes": x_bytes,
                "source": "os.walk 递归全部文件（不含目录；st_size 求和）",
            },
            "du": du_bytes(path),
        }
    return result


# ---------------------------------------------------------------------------
# --expected 比对
# ---------------------------------------------------------------------------

def load_expected(path):
    """加载期望 JSON（须为对象）。失败抛 DocCountError("invalid_expected")。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except OSError as e:
        raise DocCountError("invalid_expected", "无法读取期望文件：%s" % e, {"path": path})
    except json.JSONDecodeError as e:
        raise DocCountError("invalid_expected", "期望文件不是合法 JSON：%s" % e, {"path": path})
    if not isinstance(data, dict):
        raise DocCountError("invalid_expected", "期望文件必须是 JSON 对象", {"path": path})
    return data


def _diff(exp, act, path, diffs):
    if isinstance(exp, dict):
        if not isinstance(act, dict):
            diffs.append({"path": path or "<root>", "kind": "mismatch",
                          "expected": exp, "actual": act})
            return
        for k in sorted(exp):
            if k == "root":  # root 随环境变化，忽略
                continue
            v = exp[k]
            sub = ("%s.%s" % (path, k)) if path else k
            if k not in act:
                diffs.append({"path": sub, "kind": "missing", "expected": v})
            else:
                _diff(v, act[k], sub, diffs)
    else:
        if exp != act:
            diffs.append({"path": path or "<root>", "kind": "mismatch",
                          "expected": exp, "actual": act})


def compare_expected(expected, result):
    """逐项比对期望与实际，返回差异列表。

    期望含 "counts" 键 → 仅比对 counts；否则比对整个对象（忽略 root）。
    期望可为实际结果的子集（只比对期望中出现的键）。
    差异路径与 JSON 结构一致（如 counts.sdk_xmnpu.disk.count）。
    """
    if "counts" in expected:
        target_exp, target_act, base = expected["counts"], result["counts"], "counts"
    else:
        target_exp = {k: v for k, v in expected.items() if k != "root"}
        target_act, base = result, ""
    diffs = []
    _diff(target_exp, target_act, base, diffs)
    return diffs


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------

def _print_error(kind, message, as_json, detail=None):
    print("错误[%s]：%s" % (kind, message), file=sys.stderr)
    if as_json:
        err = {"kind": kind, "message": message}
        if detail:
            err["detail"] = detail
        print(json.dumps({"error": err}, ensure_ascii=False, sort_keys=True))


def _print_human(result):
    c = result["counts"]
    print("项目计数校验（只读，不修改任何文件）")
    print("root: %s" % result["root"])
    print("schema_version: %d" % result["schema_version"])
    print()
    print("[tools / notes]")
    print("  tools 顶层 *.py 文件数   : %d" % c["tools_top_level_py"]["value"])
    print("  notes 顶层 *.md 文件数   : %d" % c["notes_md"]["value"])
    print("  notes 顶层全部文件数     : %d" % c["notes_top_level_files"]["value"])
    print()
    print("[sdk/xmnpu]")
    t = c["sdk_xmnpu"]["tracked"]
    if t["status"] == "ok":
        print("  git tracked 文件数/file_bytes : %d / %d 字节" % (t["count"], t["file_bytes"]))
    else:
        print("  git tracked : unavailable（%s）" % t.get("reason", ""))
    d = c["sdk_xmnpu"]["disk"]
    print("  磁盘全部文件数/file_bytes : %d / %d 字节" % (d["count"], d["file_bytes"]))
    u = c["sdk_xmnpu"]["du"]
    if u["status"] == "ok":
        print("  du -sb du_bytes              : %d 字节" % u["du_bytes"])
    else:
        print("  du -sb : unavailable（%s）" % u.get("reason", ""))
    if result["extra_dirs"]:
        print()
        print("[额外目录]")
        for name in sorted(result["extra_dirs"]):
            e = result["extra_dirs"][name]
            ed = e["disk"]
            print("  %s (%s)" % (name, e["path"]))
            print("    磁盘全部文件数/file_bytes : %d / %d 字节" % (ed["count"], ed["file_bytes"]))
            et = e["tracked"]
            if et["status"] == "ok":
                print("    git tracked 文件数/file_bytes : %d / %d 字节" % (et["count"], et["file_bytes"]))
            else:
                print("    git tracked : unavailable（%s）" % et.get("reason", ""))
            eu = e["du"]
            if eu["status"] == "ok":
                print("    du -sb du_bytes              : %d 字节" % eu["du_bytes"])
            else:
                print("    du -sb : unavailable（%s）" % eu.get("reason", ""))
    print()
    print("口径：tracked=仅 git 跟踪；disk=os.walk 全部文件（st_size）；du=du -sb 表观字节（含目录 inode）。")


def _print_diffs_human(diffs):
    if not diffs:
        print("期望比对：一致")
        return
    print("期望比对：不一致（%d 项）" % len(diffs))
    for d in diffs:
        if d["kind"] == "missing":
            print("  - %s：期望 %r（实际缺少该键）" % (d["path"], d["expected"]))
        else:
            print("  - %s：期望 %r，实际 %r" % (d["path"], d["expected"], d["actual"]))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _default_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="只读的项目计数校验工具（Q8）：绝不修改任何文件。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument("--json", action="store_true",
                        help="输出稳定 JSON（键排序、无时间戳）")
    parser.add_argument("--root", default=None, metavar="PATH",
                        help="项目根目录（默认：本脚本 tools/ 的上一级目录）")
    parser.add_argument("--extra-dir", action="append", default=[], metavar="NAME=PATH",
                        help="额外统计一个目录（可重复），格式 NAME=PATH")
    parser.add_argument("--expected", default=None, metavar="FILE",
                        help="加载期望 JSON 逐项比对（0=一致，1=不一致）")
    args = parser.parse_args(argv)

    root = args.root if args.root else _default_root()

    extra = {}
    for spec in args.extra_dir:
        name, sep, path = spec.partition("=")
        name = name.strip()
        if not sep or not name or not path.strip():
            _print_error("bad_args", "--extra-dir 须为 NAME=PATH：%s" % spec, args.json)
            return EXIT_ERROR
        extra[name] = path.strip()

    try:
        result = collect_counts(root, extra)
    except DocCountError as e:
        _print_error(e.kind, e.message, args.json, e.detail)
        return EXIT_ERROR

    exit_code = EXIT_OK
    if args.expected:
        try:
            expected = load_expected(args.expected)
        except DocCountError as e:
            _print_error(e.kind, e.message, args.json, e.detail)
            return EXIT_ERROR
        diffs = compare_expected(expected, result)
        exit_code = EXIT_OK if not diffs else EXIT_MISMATCH
        if args.json:
            payload = {"result": result, "expected_match": not diffs, "diffs": diffs}
            print(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2))
        else:
            _print_human(result)
            print()
            _print_diffs_human(diffs)
    else:
        if args.json:
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
        else:
            _print_human(result)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())